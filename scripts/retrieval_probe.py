"""LLM 없이 "예시 검색이 줄 수 있는 신호"를 측정한다.

측정 항목 (모두 집계값만 출력·저장, 레코드 텍스트는 출력하지 않음)
1. 템플릿화 지표
   - dense 평균 cosine: 전체 쌍 / 같은 라벨 쌍 / 다른 라벨 쌍, 그 차이(라벨 분리도)
   - 템플릿 문장 비율: 정규화한 문장이 풀 문서의 min_df 이상에 나타나면 템플릿 문장으로 보고,
     문서당 템플릿 문장 비율·글자 비율의 평균
2. 검색 이웃의 라벨 신호 (방법: bm25 / dense / hybrid)
   - match@k: 이웃 k개 중 질의와 라벨이 같은 비율 (전체, 라벨별), 무작위 기대값과 비교
   - kNN 다수결 분류의 macro-F1 (이웃 라벨만으로 분류했을 때)
   - 질의: 풀 leave-one-out 과 별도 질의 셋(dev). test 라벨은 쓰지 않는다
3. 풀 크기 곡선: 풀을 n개로 무작위 축소(seed 반복)했을 때 dev 질의의 match@k, kNN macro-F1

사용 예
  python -m scripts.retrieval_probe --domain mri_epilepsy --pool data/real/pool.jsonl \
      --queries data/real/dev.jsonl --tag real --out-dir outputs/retrieval_probe
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from engine.retrieval import HybridRetriever, TemplateFilter, load_embedder, norm_sentence, split_sentences
from engine.schema import load_domain, load_records

METHODS = ("bm25", "dense", "hybrid")


# ---------- 템플릿화 지표 ----------

def template_stats(texts: list[str], min_df_frac: float) -> dict:
    """문장 수준 템플릿 비율. min_df_frac 이상의 문서에 나오는 문장을 템플릿 문장으로 본다."""
    docs = [[n for n in (norm_sentence(s) for s in split_sentences(t)) if n] for t in texts]
    df = Counter(s for d in docs for s in set(d))
    min_df = max(2, int(np.ceil(min_df_frac * len(docs))))
    common = {s for s, c in df.items() if c >= min_df}
    sent_frac, char_frac = [], []
    for d in docs:
        if not d:
            continue
        sent_frac.append(sum(s in common for s in d) / len(d))
        tot = sum(len(s) for s in d)
        char_frac.append(sum(len(s) for s in d if s in common) / tot if tot else 0.0)
    return {
        "min_df": min_df,
        "n_template_sentences": len(common),
        "n_unique_sentences": len(df),
        "mean_template_sentence_frac": float(np.mean(sent_frac)),
        "mean_template_char_frac": float(np.mean(char_frac)),
    }


def cosine_stats(emb: np.ndarray, labels: list[str]) -> dict:
    sims = emb @ emb.T
    n = len(labels)
    iu = np.triu_indices(n, k=1)
    lab = np.array(labels)
    same = lab[iu[0]] == lab[iu[1]]
    v = sims[iu]
    per_label = {}
    for c in sorted(set(labels)):
        m = (lab[iu[0]] == c) & (lab[iu[1]] == c)
        if m.any():
            per_label[c] = float(v[m].mean())
    return {
        "mean_cos_all": float(v.mean()),
        "mean_cos_same_label": float(v[same].mean()),
        "mean_cos_diff_label": float(v[~same].mean()),
        "separation": float(v[same].mean() - v[~same].mean()),
        "mean_cos_within_label": per_label,
    }


# ---------- 검색 이웃 신호 ----------

def macro_f1(y_true: list[str], y_pred: list[str], classes: list[str]) -> float:
    f1s = []
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def neighbor_signal(retr: HybridRetriever, pool_labels: list[str], q_texts: list[str], q_labels: list[str],
                    q_emb: np.ndarray, k: int, method: str, classes: list[str], loo: bool) -> dict:
    match, per_label, preds, hit = [], defaultdict(list), [], []
    for qi, (qt, ql) in enumerate(zip(q_texts, q_labels)):
        hits = retr.search(qt, k, method=method, query_vec=q_emb[qi], exclude=[qi] if loo else [])
        nl = [pool_labels[h.index] for h in hits]
        m = sum(x == ql for x in nl) / k
        match.append(m)
        per_label[ql].append(m)
        hit.append(any(x == ql for x in nl))
        # 다수결 (동률이면 상위 순위 이웃 라벨)
        cnt = Counter(nl)
        best = max(cnt.values())
        preds.append(next(x for x in nl if cnt[x] == best))
    prior = Counter(pool_labels)
    n = len(pool_labels)
    return {
        "match_at_k": float(np.mean(match)),
        "hit_at_k": float(np.mean(hit)),
        "chance_match": float(np.mean([prior[ql] / n for ql in q_labels])),
        "match_at_k_by_label": {c: float(np.mean(v)) for c, v in sorted(per_label.items())},
        "knn_macro_f1": macro_f1(q_labels, preds, classes),
        "knn_accuracy": float(np.mean([p == t for p, t in zip(preds, q_labels)])),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="mri_epilepsy")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--queries", required=True, help="별도 질의 셋 (dev). test는 쓰지 않는다")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default="outputs/retrieval_probe")
    ap.add_argument("--k", type=int, default=None, help="기본값: domain.yaml top_k")
    ap.add_argument("--pool-sizes", type=int, nargs="*", default=[50, 100, 200, 400, 600])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-df-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strip-min-df-frac", type=float, default=None,
                    help="지정하면 풀에서 이 비율 이상 반복되는 문장을 검색 입력에서 지운다 (TemplateFilter)")
    args = ap.parse_args(argv)

    t0 = time.time()
    dom = load_domain(args.domain)
    k = args.k or dom.top_k
    lf, tf = dom.primary_field, dom.text_field
    classes = dom.fields[lf].allowed
    pool = load_records(args.pool)
    qs = load_records(args.queries)
    p_texts, p_labels = [r[tf] for r in pool], [r[lf] for r in pool]
    q_texts, q_labels = [r[tf] for r in qs], [r[lf] for r in qs]
    strip_info = None
    if args.strip_min_df_frac is not None:
        filt = TemplateFilter(args.strip_min_df_frac).fit(p_texts)
        emptied = [not filt.residual(t).strip() for t in p_texts]
        strip_info = {
            "min_df_frac": args.strip_min_df_frac, "min_df": filt.min_df, "n_templates": len(filt.templates),
            "pool_fallback_to_full_frac": sum(emptied) / len(p_texts),
            "pool_fallback_by_label": {c: sum(e for e, l in zip(emptied, p_labels) if l == c) for c in classes},
        }
        # 풀에만 맞춘 필터를 풀과 질의에 똑같이 적용 (라벨 미사용)
        p_texts = [filt.transform(t) for t in p_texts]
        q_texts = [filt.transform(t) for t in q_texts]

    embed = load_embedder(dom.embedding_model)
    p_emb, q_emb = embed(p_texts), embed(q_texts)

    res: dict = {
        "meta": {
            "tag": args.tag, "domain": dom.name, "pool": args.pool, "queries": args.queries,
            "n_pool": len(pool), "n_queries": len(qs), "label_field": lf, "k": k,
            "embedding_model": dom.embedding_model, "rrf_k": 60, "seed": args.seed,
            "pool_sizes": args.pool_sizes, "repeats": args.repeats, "min_df_frac": args.min_df_frac,
            "strip_templates": strip_info,
            "pool_label_counts": dict(Counter(p_labels)), "query_label_counts": dict(Counter(q_labels)),
            "created": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
        },
        "template": template_stats(p_texts, args.min_df_frac),
        "cosine": cosine_stats(p_emb, p_labels),
    }

    full = HybridRetriever([r["id"] for r in pool], p_texts, embeddings=p_emb)
    res["loo"] = {m: neighbor_signal(full, p_labels, p_texts, p_labels, p_emb, k, m, classes, loo=True)
                  for m in METHODS}
    res["dev"] = {m: neighbor_signal(full, p_labels, q_texts, q_labels, q_emb, k, m, classes, loo=False)
                  for m in METHODS}

    # 풀 크기 곡선 (hybrid만, 전체 풀도 포함)
    rng = np.random.default_rng(args.seed)
    curve = []
    for n in [s for s in args.pool_sizes if s < len(pool)] + [len(pool)]:
        reps = 1 if n == len(pool) else args.repeats
        rows = []
        for _ in range(reps):
            idx = np.sort(rng.choice(len(pool), size=n, replace=False))
            sub = HybridRetriever([pool[i]["id"] for i in idx], [p_texts[i] for i in idx], embeddings=p_emb[idx])
            sl = [p_labels[i] for i in idx]
            r = neighbor_signal(sub, sl, q_texts, q_labels, q_emb, k, "hybrid", classes, loo=False)
            r["n_rare_in_pool"] = {c: sl.count(c) for c in classes}
            rows.append(r)
        curve.append({
            "pool_size": n, "repeats": reps,
            "match_at_k": float(np.mean([r["match_at_k"] for r in rows])),
            "match_at_k_sd": float(np.std([r["match_at_k"] for r in rows])),
            "knn_macro_f1": float(np.mean([r["knn_macro_f1"] for r in rows])),
            "knn_macro_f1_sd": float(np.std([r["knn_macro_f1"] for r in rows])),
            "match_at_k_by_label": {c: float(np.mean([r["match_at_k_by_label"].get(c, np.nan) for r in rows]))
                                    for c in classes},
        })
    res["pool_size_curve"] = curve
    res["meta"]["elapsed_s"] = round(time.time() - t0, 1)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(res)
    print(f"saved -> {out / (args.tag + '.json')}")


def print_summary(res: dict) -> None:
    m, t, c = res["meta"], res["template"], res["cosine"]
    print(f"[{m['tag']}] pool={m['n_pool']} queries={m['n_queries']} k={m['k']}")
    if m.get("strip_templates"):
        st = m["strip_templates"]
        print(f"strip: min_df={st['min_df']} templates={st['n_templates']} "
              f"fallback_to_full={st['pool_fallback_to_full_frac']:.3f} by_label={st['pool_fallback_by_label']}")
    print(f"template: sent_frac={t['mean_template_sentence_frac']:.3f} char_frac={t['mean_template_char_frac']:.3f} "
          f"(template sents {t['n_template_sentences']}/{t['n_unique_sentences']}, min_df={t['min_df']})")
    print(f"cosine: all={c['mean_cos_all']:.3f} same={c['mean_cos_same_label']:.3f} "
          f"diff={c['mean_cos_diff_label']:.3f} sep={c['separation']:.3f}")
    for split in ("loo", "dev"):
        for meth, r in res[split].items():
            print(f"{split:4} {meth:6} match@k={r['match_at_k']:.3f} (chance {r['chance_match']:.3f}) "
                  f"hit@k={r['hit_at_k']:.3f} knnF1={r['knn_macro_f1']:.3f}")
    print("dev hybrid match@k by label:",
          {k: round(v, 2) for k, v in res["dev"]["hybrid"]["match_at_k_by_label"].items()})
    for row in res["pool_size_curve"]:
        print(f"pool={row['pool_size']:4} match@k={row['match_at_k']:.3f}±{row['match_at_k_sd']:.3f} "
              f"knnF1={row['knn_macro_f1']:.3f}±{row['knn_macro_f1_sd']:.3f}")


if __name__ == "__main__":
    main()
