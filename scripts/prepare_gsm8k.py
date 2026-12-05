#!/usr/bin/env python3
"""Prepare a new deterministic split, never evaluate the official test set.

Download separately from the pinned upstream URL, then run this script with
the source directory containing train.jsonl, test.jsonl, and LICENSE.
No model import, GPU, or network access occurs in this script.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frozen_skip.task_data import jsonl_bytes, numeric_answer, question_id

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
URL = f"https://github.com/openai/grade-school-math/tree/{REVISION}"
EXPECTED = {
    "train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "LICENSE": "86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b",
}
SPLIT_SALT = "frozen-skip-gsm8k-recovery-v1"
SUFFIX = "\nShow your reasoning, then put the final numeric answer on a separate line beginning with #### (for example, #### 42)."


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(source: Path, out: Path):
    raw = {name: (source / name).read_bytes() for name in EXPECTED}
    for name, expected in EXPECTED.items():
        if digest(raw[name]) != expected:
            raise ValueError(f"Source digest mismatch: {name}")
    train = jsonl_bytes(raw["train.jsonl"])
    test = jsonl_bytes(raw["test.jsonl"])
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError("Unexpected source counts")
    def convert(row):
        question, answer = row["question"], row["answer"]
        if not isinstance(question, str) or not question.strip() or numeric_answer(answer) is None:
            raise ValueError("Invalid source row")
        return {"id": question_id(question), "prompt": question.strip() + SUFFIX,
                "answer": answer, "task": "gsm8k"}
    train, test = [convert(row) for row in train], [convert(row) for row in test]
    ids = [row["id"] for row in train + test]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate normalized question")
    train.sort(key=lambda row: (digest((SPLIT_SALT + row["id"]).encode()), row["id"]))
    sets = {"dev": train[:512], "pilot": train[512:768],
            "train": train[768:], "test": test}
    # Fail closed: never overwrite an existing experiment split.
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "gsm8k_recovery_split_v1", "source": URL,
                "source_revision": REVISION, "license": "MIT",
                "source_sha256": EXPECTED, "split_salt": SPLIT_SALT,
                "split_algorithm": "sort train by SHA256(salt + normalized_question_sha256), dev first 512, pilot next 256, train remainder; preserve official test order",
                "normalization": "Unicode NFKC, casefold, collapse whitespace",
                "test_model_evaluation": False, "sets": {}}
    for name, rows in sets.items():
        data = ("\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                          for row in rows) + "\n").encode("utf-8")
        (out / f"{name}.jsonl").write_bytes(data)
        manifest["sets"][name] = {"count": len(rows), "sha256": digest(data)}
    (out / "LICENSE").write_bytes(raw["LICENSE"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.source, a.out), indent=2, sort_keys=True))
