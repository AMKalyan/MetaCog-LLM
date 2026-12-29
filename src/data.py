"""Builds the FIXED question sets once, so every model sees identical questions.

Run:  python -m src.data
"""
import json
import random
from collections import defaultdict

from . import config as C


def build_mmlu():
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subject = defaultdict(list)
    for i, subj in enumerate(ds["subject"]):
        by_subject[subj].append(i)

    rng = random.Random(C.SEED)
    items = []
    for subj in sorted(by_subject):
        idxs = by_subject[subj]
        for i in sorted(rng.sample(idxs, min(C.MMLU_PER_SUBJECT, len(idxs)))):
            r = ds[i]
            items.append({
                "id": f"mmlu-{i}",
                "subject": subj,
                "question": r["question"],
                "choices": r["choices"],
                "answer": C.LETTERS[r["answer"]],
            })
    return items


def build_arc():
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for r in ds:
        labels = r["choices"]["label"]
        # Keep only 4-option questions so chance level is 25% everywhere
        if len(labels) != 4 or r["answerKey"] not in labels:
            continue
        items.append({
            "id": f"arc-{r['id']}",
            "subject": "arc",
            "question": r["question"],
            "choices": r["choices"]["text"],
            "answer": C.LETTERS[labels.index(r["answerKey"])],
        })
    rng = random.Random(C.SEED)
    rng.shuffle(items)
    return sorted(items[: C.ARC_N], key=lambda x: x["id"])


def save(items, name):
    path = C.DATA_DIR / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Saved {len(items):>5} items -> {path}")


def load_items(name):
    path = C.DATA_DIR / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.data` first.")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    C.DATA_DIR.mkdir(exist_ok=True)
    mmlu = build_mmlu()
    save(mmlu, "mmlu")
    rng = random.Random(C.SEED + 1)
    reflect = sorted(rng.sample(mmlu, min(C.REFLECT_N, len(mmlu))), key=lambda x: x["id"])
    save(reflect, "mmlu_reflect")
    save(build_arc(), "arc")


if __name__ == "__main__":
    main()
