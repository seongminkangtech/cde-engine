"""7-arm ablation: 예시 검색이 LLM 분류에 주는 효과를 분해한다.

arm
- baseline      : 고정 few-shot 3개
- rule          : + 규칙(rules.md)
- rag           : + 검색 예시 k개 (hybrid, 라벨 포함)
- rule_rag      : + 규칙 + 검색 예시
- count_matched : + 풀에서 무작위 예시 k개   → 예시 "개수" 효과 분리 (rag 와 비교)
- oracle        : + 정답과 같은 주 라벨 예시 k개 (검색 순위 상위) → 검색이 완벽할 때의 상한
- shuffled      : rag 와 같은 이웃 텍스트, 라벨만 무작위 풀 레코드의 것으로 교체 → 라벨 복사 여부

출력 (실데이터면 로컬 전용 경로에 저장, 화면에는 집계만)
- <out>/<tag>/preds.jsonl : 레코드별 예측·근거 (텍스트 없음)
- <out>/<tag>/metrics.json: arm별 지표, baseline 대비 paired bootstrap, 라벨 복사율

사용 예
  python -m scripts.eval_ablation --pool data/real/pool.jsonl --eval data/real/dev.jsonl --tag real_dev \
      --out-dir data/eval
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from engine import metrics as M
from engine.config import get_settings
from engine.llm_client import LLMClient
from engine.pipeline import Classifier
from engine.retrieval import HybridRetriever, load_embedder
from engine.schema import load_domain, load_records

ALL_ARMS = ["baseline", "rule", "rag", "rule_rag", "count_matched", "oracle", "shuffled"]
ARM_RULE = {"rule", "rule_rag"}
INVALID = "__invalid__"
COMPARISONS = [("rule", "baseline"), ("rag", "baseline"), ("rule_rag", "baseline"), ("rule_rag", "rule"),
               ("count_matched", "baseline"), ("rag", "count_matched"), ("oracle", "baseline"),
               ("oracle", "rag"), ("shuffled", "rag")]


def build_examples(clf: Classifier, eval_recs, pool, k: int, seed: int, plf: str) -> dict[str, list]:
    """arm별 질의마다 넣을 예시 목록. 검색은 질의당 한 번만."""
    rng = np.random.default_rng(seed)
    n = len(pool)
    out = {"rag": [], "count_matched": [], "oracle": [], "shuffled": []}
    tf = clf.domain.text_field
    for rec in eval_recs:
        ex_ids = [rec["id"]]  # 같은 id 가 풀에 있으면 제외 (누수 방지)
        ranked = clf.retrieve(rec[tf], k=n, exclude_ids=ex_ids)
        top = ranked[:k]
        out["rag"].append(top)
        out["count_matched"].append([pool[i] for i in rng.choice(n, size=k, replace=False)])
        same = [r for r in ranked if r[plf] == rec[plf]][:k]
        out["oracle"].append(same)
        shuffled = []
        for r in top:
            donor = pool[int(rng.integers(0, n))]
            shuffled.append({**r, **{f: donor[f] for f in clf.domain.fields}})
        out["shuffled"].append(shuffled)
    return out


def majority(labels: list[str]) -> str | None:
    if not labels:
        return None
    cnt = Counter(labels)
    best = max(cnt.values())
    return next(x for x in labels if cnt[x] == best)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="mri_epilepsy")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default="outputs/eval")
    ap.add_argument("--arms", nargs="+", default=ALL_ARMS, choices=ALL_ARMS)
    ap.add_argument("--limit", type=int, default=None, help="앞에서 n건만 (스모크용)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args(argv)

    t0 = time.time()
    dom = load_domain(args.domain)
    k, plf, tf = dom.top_k, dom.primary_field, dom.text_field
    pool = load_records(args.pool)
    ev = load_records(args.eval)[: args.limit]
    if {r["id"] for r in pool} & {r["id"] for r in ev}:
        raise SystemExit("pool 과 eval 의 id 가 겹침 (누수)")

    embed = load_embedder(dom.embedding_model)
    retr = HybridRetriever([r["id"] for r in pool], [r[tf] for r in pool], embed_fn=embed)
    client = LLMClient()
    clf = Classifier(dom, client, retriever=retr, pool=pool)
    examples = build_examples(clf, ev, pool, k, args.seed, plf)

    def run(arm: str, i: int) -> dict:
        rec = ev[i]
        exs = examples["rag"][i] if arm == "rule_rag" else examples.get(arm, [None] * len(ev))[i]
        res = clf.classify(rec[tf], use_rule=arm in ARM_RULE, examples=exs)
        return {
            "id": rec["id"], "arm": arm, "true": {f: rec[f] for f in dom.fields},
            "pred": res["output"] or {}, "valid": res["valid"], "errors": res["errors"],
            "dependency_violations": res["dependency_violations"],
            "evidence": res["evidence"],
        }

    rows: dict[str, list[dict]] = {}
    for arm in args.arms:
        ta = time.time()
        with ThreadPoolExecutor(args.workers) as pool_ex:
            rows[arm] = list(pool_ex.map(lambda i: run(arm, i), range(len(ev))))
        print(f"  {arm:14} done ({time.time() - ta:.0f}s)", flush=True)

    # ---- 지표 ----
    def preds(arm: str, field: str) -> list[str]:
        return [(r["pred"].get(field) if r["valid"] else INVALID) for r in rows[arm]]

    truth = {f: [r[f] for r in ev] for f in dom.fields}
    res_arms = {}
    for arm in args.arms:
        a = {"n": len(ev), "invalid": sum(not r["valid"] for r in rows[arm]),
             "dependency_violations": sum(bool(r["dependency_violations"]) for r in rows[arm]),
             "mean_latency_s": float(np.mean([r["evidence"]["latency_s"] or 0 for r in rows[arm]]))}
        for f, spec in dom.fields.items():
            p = preds(arm, f)
            a[f] = {"macro_f1": M.macro_f1(truth[f], p, spec.allowed), "accuracy": M.accuracy(truth[f], p),
                    "per_class_f1": M.per_class_f1(truth[f], p, spec.allowed),
                    "per_class_recall": M.per_class_recall(truth[f], p, spec.allowed)}
        # 라벨 복사: 예측이 넣어 준 예시들의 다수결 라벨과 같은 비율 (다수결이 틀린 경우 따로)
        ex_list = examples["rag"] if arm in ("rule_rag", "baseline", "rule") else examples.get(arm)
        if ex_list is not None:
            maj = [majority([e[plf] for e in exs]) for exs in ex_list]
            p = preds(arm, plf)
            wrong = [i for i, m in enumerate(maj) if m is not None and m != truth[plf][i]]
            a["copy"] = {
                "reference_examples": "rag" if arm in ("baseline", "rule") else arm,
                "agree_with_example_majority": float(np.mean([p[i] == maj[i] for i in range(len(ev))])),
                "n_majority_wrong": len(wrong),
                "agree_when_majority_wrong": float(np.mean([p[i] == maj[i] for i in wrong])) if wrong else None,
            }
        res_arms[arm] = a

    cls = dom.fields[plf].allowed
    comps = {}
    for x, y in COMPARISONS:
        if x in rows and y in rows:
            px, py, t = preds(x, plf), preds(y, plf), truth[plf]
            comps[f"{x}-{y}"] = M.paired_bootstrap(
                lambda idx: M.macro_f1([t[i] for i in idx], [px[i] for i in idx], cls)
                - M.macro_f1([t[i] for i in idx], [py[i] for i in idx], cls),
                len(ev), args.bootstrap, args.seed)
            comps[f"{x}-{y}"]["point"] = res_arms[x][plf]["macro_f1"] - res_arms[y][plf]["macro_f1"]

    s = get_settings()
    out = {
        "meta": {"tag": args.tag, "domain": dom.name, "pool": args.pool, "eval": args.eval,
                 "n_pool": len(pool), "n_eval": len(ev), "k": k, "arms": args.arms, "seed": args.seed,
                 "bootstrap": args.bootstrap, "model": s.llm_model, "temperature": s.temperature,
                 "embedding_model": dom.embedding_model, "retrieval": "hybrid bm25+dense rrf60",
                 "eval_label_counts": dict(Counter(truth[plf])),
                 "created": datetime.now().isoformat(timespec="seconds"),
                 "elapsed_s": round(time.time() - t0, 1)},
        "arms": res_arms, "comparisons": comps,
    }
    od = Path(args.out_dir) / args.tag
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "preds.jsonl", "w", encoding="utf-8") as f:
        for arm in args.arms:
            for r in rows[arm]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (od / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(out, plf)
    print(f"saved -> {od}")


def print_summary(out: dict, plf: str) -> None:
    m = out["meta"]
    print(f"[{m['tag']}] model={m['model']} n_eval={m['n_eval']} n_pool={m['n_pool']} k={m['k']}")
    fields = [f for f in next(iter(out["arms"].values())) if isinstance(next(iter(out["arms"].values()))[f], dict)
              and "macro_f1" in next(iter(out["arms"].values()))[f]]
    for arm, a in out["arms"].items():
        cols = " ".join(f"{f}_F1={a[f]['macro_f1']:.3f}" for f in fields)
        copy = ""
        if "copy" in a:
            c = a["copy"]
            w = "-" if c["agree_when_majority_wrong"] is None else f"{c['agree_when_majority_wrong']:.2f}"
            copy = f" agree_maj={c['agree_with_example_majority']:.2f} agree_when_maj_wrong={w}(n={c['n_majority_wrong']})"
        print(f"{arm:14} {cols} {plf}_acc={a[plf]['accuracy']:.3f} invalid={a['invalid']} "
              f"dep_viol={a['dependency_violations']}{copy}")
    for name, c in out["comparisons"].items():
        print(f"  d{plf}_F1 {name:24} {c['point']:+.3f}  95%CI [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
