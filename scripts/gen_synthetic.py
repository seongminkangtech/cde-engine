"""합성 뇌전증 MRI 판독문 생성기 (규칙 기반, 외부 LLM 없음, 시드 고정).

모든 문장은 이 파일에서 새로 쓴 것이다. 실제 판독문 문장은 쓰지 않는다.

조절 변수
- diversity: low | mid | high
    low  = 기관 서식처럼 같은 문장·같은 순서 (템플릿화가 강함)
    high = 문장 표현·순서·선택 문장이 다양함
- n_pool / n_eval: 레코드 수. 라벨 분포는 불균형(희귀 카테고리 소수)을 유지
- boundary_rate: 경계 사례(다른 카테고리 단서가 섞인 문장, 부정 표현) 비율

사용 예
  python -m scripts.gen_synthetic --diversity mid --n-pool 300 --n-eval 100 \
      --out-dir domains/mri_epilepsy --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# 라벨 분포 (불균형, 합 1)
DIST = {
    "none": 0.36, "degenerative_conditions": 0.20, "epileptogenic_lesions": 0.14,
    "congenital_abnormalities": 0.11, "post_operative_changes": 0.08, "stroke": 0.05,
    "infection_inflammation": 0.03, "tumors": 0.03,
}

SIDES = ["right", "left"]
LOBES = ["frontal", "temporal", "parietal", "occipital"]

# 카테고리별 소견 문장: 각 항목은 같은 뜻의 표현 목록 (low 는 첫 표현만 사용)
FINDINGS: dict[str, list[list[str]]] = {
    "epileptogenic_lesions": [
        ["Decreased volume of the {side} hippocampus with increased T2/FLAIR signal intensity.",
         "{Side} hippocampal atrophy with high signal on FLAIR and loss of internal architecture.",
         "The {side} hippocampus is small and hyperintense on T2-weighted images."],
        ["Blurring of the gray-white matter junction in the {side} {lobe} lobe, suggestive of FCD.",
         "Focal cortical thickening with transmantle sign in the {side} {lobe} lobe, r/o FCD.",
         "Subtle cortical-subcortical signal change in the {side} {lobe} lobe, compatible with focal cortical dysplasia."],
    ],
    "congenital_abnormalities": [
        ["Nodular gray matter heterotopia along the {side} lateral ventricle.",
         "Subependymal heterotopic gray matter nodules adjacent to the {side} ventricle.",
         "Periventricular nodules isointense to gray matter on the {side}, consistent with heterotopia."],
        ["Polymicrogyria in the {side} perisylvian region.",
         "Irregular, small gyri in the {side} perisylvian cortex, suggestive of polymicrogyria.",
         "Abnormal cortical gyration of the {side} perisylvian area."],
        ["Arachnoid cyst in the {side} middle cranial fossa.",
         "CSF-signal cystic lesion in the {side} temporal fossa, likely developmental arachnoid cyst.",
         "Extra-axial cyst following CSF signal in the {side} middle fossa."],
    ],
    "degenerative_conditions": [
        ["Diffuse cerebral atrophy with prominent sulci and ventricles.",
         "Generalized volume loss of the brain, more than expected for age.",
         "Global brain atrophy with widening of the cortical sulci."],
        ["Bilateral hippocampal atrophy without focal signal change.",
         "Both hippocampi are small and symmetric, without asymmetric signal abnormality.",
         "Symmetric volume loss of both hippocampi."],
        ["Moderate confluent white matter hyperintensities in both cerebral hemispheres.",
         "Extensive periventricular and deep white matter T2 hyperintensities, small vessel disease.",
         "Confluent chronic white matter changes in the bilateral centrum semiovale."],
    ],
    "post_operative_changes": [
        ["s/p {side} anterior temporal lobectomy with resection cavity.",
         "Postoperative change after {side} ATL, with surgical cavity and surrounding gliosis.",
         "Resection cavity in the {side} temporal lobe following lobectomy."],
        ["s/p {side} {lobe} craniotomy and lesionectomy, encephalomalacia at the operative site.",
         "Encephalomalacic change in the {side} {lobe} lobe at the previous surgical site.",
         "Surgical defect with gliosis in the {side} {lobe} lobe after resection."],
    ],
    "infection_inflammation": [
        ["T2 hyperintensity and swelling of the {side} medial temporal lobe, suggestive of encephalitis.",
         "Signal change of the {side} mesial temporal lobe and insula, r/o limbic encephalitis.",
         "Asymmetric FLAIR hyperintensity of the {side} medial temporal structures, inflammatory process."],
        ["Ring-enhancing lesion in the {side} {lobe} lobe, likely granuloma.",
         "Small calcified granuloma in the {side} {lobe} lobe.",
         "Enhancing nodular lesion with perilesional edema in the {side} {lobe} lobe, infectious granuloma."],
    ],
    "tumors": [
        ["Non-enhancing T2 hyperintense mass in the {side} {lobe} lobe, r/o low grade glioma.",
         "Infiltrative mass lesion of the {side} {lobe} lobe, suspicious for glioma.",
         "Cortical-based cystic mass in the {side} {lobe} lobe, r/o DNET or ganglioglioma."],
        ["Enhancing mass in the {side} {lobe} lobe with surrounding edema.",
         "Heterogeneously enhancing tumor in the {side} {lobe} lobe.",
         "Mass lesion with mass effect in the {side} {lobe} lobe, neoplasm suspected."],
    ],
    "stroke": [
        ["Old infarction in the {side} MCA territory.",
         "Chronic territorial infarct of the {side} middle cerebral artery territory.",
         "Encephalomalacia in the {side} MCA territory, sequela of previous infarction."],
        ["Chronic lacunar infarcts in the {side} basal ganglia.",
         "Old lacunes in the {side} thalamus and basal ganglia.",
         "Small chronic infarcts in the {side} deep gray matter."],
    ],
}

# 정상 서식 문장 (모든 판독문 공통 배경)
BACKGROUND: list[list[str]] = [
    ["No abnormal signal intensity in the brain parenchyma.",
     "Brain parenchyma shows no abnormal signal.",
     "No parenchymal signal abnormality is seen."],
    ["Ventricles and sulci are within normal limits.",
     "The ventricular system and sulci are unremarkable.",
     "Normal size of the ventricles and cortical sulci."],
    ["Both hippocampi are symmetric in size and signal intensity.",
     "No asymmetry of the hippocampi.",
     "Hippocampal formations are symmetric without signal change."],
    ["No midline shift.", "Midline structures are in place.", "No mass effect or midline shift."],
    ["No abnormal enhancement.", "No pathologic enhancement after contrast.", "Contrast study shows no abnormal enhancement."],
]

NORMAL_CONCLUSION = ["No significant abnormality.", "Unremarkable brain MRI.", "Normal study (WNL)."]
CONCLUSION = {
    "epileptogenic_lesions": ["Epileptogenic lesion as above.", "Findings suggestive of an epileptogenic focus.",
                              "Lesion compatible with seizure focus."],
    "congenital_abnormalities": ["Developmental anomaly as above.", "Malformation of brain development.",
                                 "Congenital anomaly as described."],
    "degenerative_conditions": ["Degenerative change as above.", "Atrophic and chronic change.",
                                "Findings consistent with degenerative process."],
    "post_operative_changes": ["Postoperative state.", "Postoperative change as described.", "s/p surgery, as above."],
    "infection_inflammation": ["Infectious or inflammatory process as above.", "Inflammatory change suspected.",
                               "Findings suggestive of infection or inflammation."],
    "tumors": ["Mass lesion, neoplasm suspected.", "Tumor as described.", "r/o neoplasm."],
    "stroke": ["Chronic infarction.", "Old ischemic change as above.", "Sequela of stroke."],
}

# 경계 사례: (진짜 카테고리, 추가 문장 표현들). 다른 카테고리 단서이지만 규칙상 진짜 카테고리가 맞다
BOUNDARY: dict[str, list[str]] = {
    "none": ["Mild nonspecific white matter hyperintensities, likely insignificant.",
             "A few tiny T2 hyperintense foci in the subcortical white matter, nonspecific.",
             "No evidence of hippocampal sclerosis or FCD."],
    "degenerative_conditions": ["Slight asymmetry of the hippocampi, within normal variation, without signal change."],
    "post_operative_changes": ["No recurrent tumor is seen.", "No evidence of new infarction."],
    "stroke": ["No history of surgery is noted."],
    "epileptogenic_lesions": ["No other lesion. No evidence of tumor."],
    "tumors": ["No evidence of hippocampal sclerosis."],
}

DIV_LEVEL = {"low": 0, "mid": 1, "high": 2}


def _pick(options: list[str], rng: random.Random, level: int) -> str:
    """level 0: 첫 표현만, 1: 앞 두 개 중, 2: 전체 중."""
    return rng.choice(options[: 1 + level]) if level < 2 else rng.choice(options)


def _fill(s: str, rng: random.Random) -> str:
    side, lobe = rng.choice(SIDES), rng.choice(LOBES)
    return s.replace("{Side}", side.capitalize()).replace("{side}", side).replace("{lobe}", lobe)


def make_report(label: str, rng: random.Random, diversity: str, boundary_rate: float) -> str:
    lv = DIV_LEVEL[diversity]
    bg = [_pick(opts, rng, lv) for opts in BACKGROUND]
    findings: list[str] = []
    if label != "none":
        groups = FINDINGS[label]
        findings.append(_fill(_pick(rng.choice(groups), rng, lv), rng))
        # 병변이 있으면 모순되는 배경 문장은 뺀다
        if label in ("epileptogenic_lesions", "degenerative_conditions", "post_operative_changes"):
            bg = [b for b in bg if "hippocamp" not in b.lower()] if "hippocamp" in findings[0].lower() else bg
        bg = [b for b in bg if "parenchyma" not in b.lower() and "parenchymal" not in b.lower()]
        if label == "degenerative_conditions":
            bg = [b for b in bg if "ventric" not in b.lower()]
    if rng.random() < boundary_rate and label in BOUNDARY:
        extra = _pick(BOUNDARY[label], rng, 2)
        findings.append(extra)
        for key in ("hippocamp", "white matter"):
            if key in extra.lower():  # 같은 구조를 말하는 배경 문장과 모순되지 않게
                bg = [b for b in bg if key not in b.lower()]
    concl = _pick(NORMAL_CONCLUSION if label == "none" else CONCLUSION[label], rng, lv)

    body = findings + bg
    if lv == 2:
        rng.shuffle(body)
        if rng.random() < 0.3:
            body = body[:-1]  # 선택 문장 생략
    head = "Findings:" if lv < 2 else rng.choice(["Findings:", "FINDINGS:", "Description:"])
    tail = "Conclusion:" if lv < 2 else rng.choice(["Conclusion:", "IMPRESSION:", "Impression:"])
    return f"{head} {' '.join(body)} {tail} {concl}"


def sample_labels(n: int, rng: random.Random) -> list[str]:
    """분포를 따르되 모든 카테고리가 최소 1건은 나오게 한다."""
    labels = list(DIST)
    out = labels[:] if n >= len(labels) else []
    out += rng.choices(labels, weights=[DIST[x] for x in labels], k=n - len(out))
    rng.shuffle(out)
    return out


def generate(n: int, prefix: str, rng: random.Random, diversity: str, boundary_rate: float) -> list[dict]:
    recs = []
    for i, lab in enumerate(sample_labels(n, rng), 1):
        recs.append({"id": f"{prefix}{i:05d}", "report": make_report(lab, rng, diversity, boundary_rate),
                     "abnormality": "normal" if lab == "none" else "abnormal", "finding": lab})
    return recs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diversity", choices=list(DIV_LEVEL), default="mid")
    ap.add_argument("--n-pool", type=int, default=300)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--boundary-rate", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--suffix", default="", help="파일명 접미사 (예: _low)")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, n, prefix in (("pool", args.n_pool, "SYNP"), ("eval", args.n_eval, "SYNE")):
        recs = generate(n, prefix, rng, args.diversity, args.boundary_rate)
        with open(out / f"{name}{args.suffix}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}{args.suffix}: {n} records ({args.diversity}, seed {args.seed})")


if __name__ == "__main__":
    main()
