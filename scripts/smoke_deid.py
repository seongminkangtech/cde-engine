"""로컬 LLM 비식별화 동작 확인. 입력은 전부 합성 문장이므로 결과를 출력해도 된다."""

from collections import Counter

from scripts.deidentify import deidentify_text, make_llm_scrubber

SYNTHETIC = [
    "Synthetic report. Compared with prior MRI on 2021-03-04. Rt hippocampal atrophy with T2/FLAIR high signal, "
    "suggestive of HS. Read by Dr. Park Minjun, Example University Hospital, Dept. of Radiology.",
    "Synthetic report. No abnormal signal intensity in the brain parenchyma. r/o FCD in Lt frontal lobe is not "
    "supported. Contact: 02-555-0101. Patient Lee Soyeon, reg. no 98765432.",
    "Synthetic report. s/p Lt ATL. Encephalomalacia at the resection cavity. No new lesion.",
]


def main() -> None:
    scrub = make_llm_scrubber()
    for t in SYNTHETIC:
        stats = Counter()
        print(deidentify_text(t, stats, scrub))
        print("  ", dict(stats))


if __name__ == "__main__":
    main()
