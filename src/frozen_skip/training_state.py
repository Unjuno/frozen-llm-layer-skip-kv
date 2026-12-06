"""Atomic, opt-in resume of a group-boundary RLOO run.

The resume file is not an evaluation checkpoint. Exact continuation is tested
on CPU; no cross-device / cross-version reproducibility is claimed.
"""
from pathlib import Path
import hashlib
import os
import random
import tempfile

import torch


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_signature():
    root = Path(__file__).resolve().parents[2]
    paths = sorted([*root.joinpath("src/frozen_skip").glob("*.py"),
                    root / "experiments/qwen3/run.py"])
    return {str(p.relative_to(root)): digest(p) for p in paths}


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".tmp.")
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


class ResumeState:
    def __init__(self, path, identity, device, *, resume=False):
        self.path = Path(path) if path else None
        self.identity = identity
        self.device = torch.device(device)
        if resume and not self.path:
            raise ValueError("--resume requires --resume-state")
        if self.path and self.path.exists() != bool(resume):
            raise ValueError("Resume file existence must match explicit --resume")
        self.resume = resume

    def save(self, head, optim, records, updates):
        if self.path is None:
            return
        atomic_save(self.path, {
            "schema": "rloo_group_resume_v1", "identity": self.identity,
            "next_group": len(records), "updates": updates, "records": records,
            "head": head.state_dict(), "optim": optim.state_dict(),
            "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        })

    def restore(self, head, optim, total):
        if not self.resume:
            return [], 0
        data = torch.load(self.path, map_location="cpu", weights_only=True)
        if data.get("schema") != "rloo_group_resume_v1" or data.get("identity") != self.identity:
            raise ValueError("Resume identity mismatch")
        cursor, updates, records = data["next_group"], data["updates"], data["records"]
        if not isinstance(records, list) or type(cursor) is not int or type(updates) is not int:
            raise ValueError("Invalid resume counters")
        if not (0 <= updates <= cursor <= total and len(records) == cursor):
            raise ValueError("Invalid resume cursor")
        if sum("loss" in r for r in records) != updates:
            raise ValueError("Resume update count mismatch")
        head.load_state_dict(data["head"], strict=True)
        optim.load_state_dict(data["optim"])
        random.setstate(data["python_rng"])
        torch.set_rng_state(data["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(data["cuda_rng"], self.device)
        elif data["cuda_rng"] is not None:
            raise ValueError("Resume device mismatch")
        return records, updates
