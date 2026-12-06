"""Strict, deterministic JSONL and GSM8K numeric-answer utilities.

Reference rows must end in the upstream strict #### numeric field.
Generated answers may also use a final explicit Markdown/TeX answer marker.
An unmarked number or arbitrary final number is not counted as correct.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import unicodedata

NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")
FINAL = re.compile(r"(?:^|\n)[ \t]*####[ \t]+([^\r\n]+)[ \t]*(?:\r?\n)?\Z")


def numeric_answer(text: str) -> Decimal | None:
    m = FINAL.search(text.strip())
    if m is None:
        return None
    value = m.group(1).strip()
    if NUMBER.fullmatch(value) is None:
        return None
    try:
        result = Decimal(value.replace(",", ""))
    except InvalidOperation:
        return None
    return result if result.is_finite() else None



# Parse only a terminal explicit answer marker, never an arbitrary last number.
# Remove common presentational wrappers without changing the numeric grammar.
# In particular Qwen3 can emit "$$\n\\boxed{#### 135}\n$$" despite the prompt.
def generated_numeric_answer(text: str) -> Decimal | None:
    strict = numeric_answer(text)
    if strict is not None:
        return strict
    tail = text.strip()
    # A closing display-math delimiter can follow the final expression.
    tail = re.sub(r"(?:\$\$|\\\]|\\\))\s*$", "", tail).rstrip()
    # Require a standalone final answer line. An inline numeric example
    # appearing at the end of an explanation is not accepted.
    line = tail.split("\n")[-1].strip()
    if line.startswith("$$"):
        line = line[2:].strip()
    if line.startswith(r"\[") or line.startswith(r"\("):
        line = line[2:].strip()
    if line.startswith("$") and line.endswith("$"):
        line = line.strip("$").strip()
    if line.startswith("**") and line.endswith("**"):
        line = line[2:-2].strip()
    marker = re.fullmatch(r"(?:####[ \t]*|final[ \t]+answer[ \t]*:[ \t]*)(.+)", line, flags=re.I)
    if marker:
        line = marker.group(1).strip()
        if line.startswith("**") and line.endswith("**"):
            line = line[2:-2].strip()
        if line.startswith("$") and line.endswith("$"):
            line = line[1:-1].strip()
    box = re.fullmatch(r"\\boxed\{\s*(?:####[ \t]*)?([^{}]+)\s*\}", line)
    if box:
        line = box.group(1).strip()
    elif not marker:
        # A literal final #### marker may follow an equation on the same
        # line. It remains an explicit marker, not a last-number heuristic.
        inline = re.search(r"(?<!#)####[ \t]+(.+)\Z", line)
        if inline is None or line.count("####") != 1:
            return None
        line = inline.group(1).strip()
        if line.startswith("**") and line.endswith("**"):
            line = line[2:-2].strip()
        if line.startswith("$") and line.endswith("$"):
            line = line[1:-1].strip()
    if NUMBER.fullmatch(line) is None:
        return None
    result = Decimal(line.replace(",", ""))
    return result if result.is_finite() else None


def normalized_question(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def question_id(question: str) -> str:
    return hashlib.sha256(normalized_question(question).encode("utf-8")).hexdigest()


def jsonl_bytes(raw: bytes):
    # splitlines() also splits U+2028/U+2029 inside a valid JSON string.
    rows = [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected nonempty JSONL objects")
    return rows


def check_task_rows(rows):
    for row in rows:
        for key in ("prompt", "answer"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Expected nonempty string {key}")
        mode = row.get("task", "legacy_exact")
        if mode not in ("legacy_exact", "gsm8k"):
            raise ValueError(f"Unknown task: {mode}")
        if mode == "gsm8k" and numeric_answer(row["answer"]) is None:
            raise ValueError("Malformed GSM8K reference answer")


def normalize_exact(text):
    return " ".join(str(text).strip().lower().split())


def task_exact(generated: str, target: str, task="legacy_exact") -> bool:
    if task == "legacy_exact":
        return normalize_exact(generated) == normalize_exact(target)
    if task != "gsm8k":
        raise ValueError("Unknown task")
    ref, got = numeric_answer(target), generated_numeric_answer(generated)
    if ref is None:
        raise ValueError("Malformed numeric reference")
    return got is not None and got == ref


# New reconstruction split; do not claim identity with the unavailable old
# workspace. These hashes are also recorded in data/gsm8k_recovery/manifest.json.
GSM8K_SPLITS = {
    "train": (6705, "5c025b1f5282e572244fd64a032f4f257f949ff8400f360525d59a99138d1115"),
    "dev": (512, "eb9f78b6d9309474036f9dc2f5974875503f774dcbfae0c2344109ddb5e0f1d9"),
    "pilot": (256, "591afdb86371cb0cd8447a0fbcc0600dba536b3ecbf23c93255b086552f3d8b1"),
    "test": (1319, "e15a81e8901bbd887a32447e21129dfae5dde9e7e22e68a97b28c4458bba0c43"),
}


def dataset_scope(raw: bytes, rows, *, operation: str, limit: int | None = None):
    """Validate data identity before selecting an optional diagnostic prefix.

    No formal test-evaluation entrypoint exists in this reconstruction. The
    official test split is rejected for BOTH operations, including renamed
    copies. The legacy debug data remain usable but are not scientific splits.
    This is a provenance check, not an adversarial data-leak prevention system.
    """
    if operation not in ("train", "evaluate"):
        raise ValueError("Unknown data operation")
    if limit is not None and (type(limit) is not int or limit < 1 or limit > len(rows)):
        raise ValueError("Example limit must be a positive integer within the split")
    tasks = {row.get("task", "legacy_exact") for row in rows}
    if len(tasks) != 1:
        raise ValueError("Do not pool different task definitions")
    task = next(iter(tasks))
    sha = hashlib.sha256(raw).hexdigest()
    role = "legacy_debug"
    if task == "gsm8k":
        matches = [name for name, spec in GSM8K_SPLITS.items() if spec == (len(rows), sha)]
        if len(matches) != 1:
            raise ValueError("Unregistered GSM8K split: regenerate the pinned data")
        role = matches[0]
        allowed = {"train"} if operation == "train" else {"dev", "pilot"}
        if role not in allowed:
            raise ValueError(f"Split {role} not allowed for {operation}; formal test remains locked")
    used = rows if limit is None else rows[:limit]
    used_bytes = ("\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                             for row in used) + "\n").encode("utf-8")
    return used, {"task": task, "dataset_split": role, "dataset_sha256": sha,
                  "dataset_total_examples": len(rows), "used_examples": len(used),
                  "used_examples_sha256": hashlib.sha256(used_bytes).hexdigest(),
                  "limit_examples": limit}
