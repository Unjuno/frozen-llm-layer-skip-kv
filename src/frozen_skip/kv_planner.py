"""Exact finite optimization of a measured additive K/V chunk-cost model.

This module does not prove floating-point kernel equivalence or actual-runtime
optimality. Integer nanosecond costs are measurements, not an oracle. A runtime
profile is tied to the exact model, implementation, device and arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import weakref


PROFILE_SCHEMA = 1
KERNEL_CONTRACT = "pack_norm_kv_rope_copy_v1"


def _natural(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")
    return value


@dataclass(frozen=True)
class Choice:
    size: int
    cost_ns: int
    scratch_bytes: int

    def __post_init__(self):
        _natural(self.size, "size", positive=True)
        _natural(self.cost_ns, "cost_ns")
        _natural(self.scratch_bytes, "scratch_bytes")


@dataclass(frozen=True)
class Plan:
    chunks: tuple[int, ...]
    predicted_cost_ns: int


class ChunkPlanner:
    """Precomputed Bellman table; per-flush selection is a bounded lookup.

    Size one must be admitted so every target up to max_tokens is feasible.
    Unmeasured or rejected sizes are never invented by interpolation.
    """

    def __init__(self, choices, *, budget_bytes: int, max_tokens: int):
        self.budget_bytes = _natural(budget_bytes, "budget_bytes")
        self.max_tokens = _natural(max_tokens, "max_tokens", positive=True)
        candidates = tuple(choices)
        if not candidates or any(not isinstance(choice, Choice) for choice in candidates):
            raise ValueError("choices must be nonempty Choice instances")
        if len({choice.size for choice in candidates}) != len(candidates):
            raise ValueError("chunk sizes must be unique")
        self.choices = tuple(sorted((choice for choice in candidates
                                    if choice.scratch_bytes <= self.budget_bytes),
                                   key=lambda choice: choice.size))
        if not self.choices or self.choices[0].size != 1:
            raise ValueError("budget must admit a numerically validated size-one choice")
        costs, counts, first = [0], [0], [0]
        for total in range(1, self.max_tokens + 1):
            best = min((choice.cost_ns + costs[total - choice.size],
                        1 + counts[total - choice.size], -choice.size)
                       for choice in self.choices if choice.size <= total)
            costs.append(best[0])
            counts.append(best[1])
            first.append(-best[2])
        self.costs = tuple(costs)
        self.first = tuple(first)
        # Independent certificate premises: no minimization is re-run here.
        _check_lower_bound(self.costs, self.choices, self.max_tokens)
        self._plans = {0: Plan((), 0)}

    def plan(self, tokens: int) -> Plan:
        _natural(tokens, "tokens")
        if tokens > self.max_tokens:
            raise ValueError("pending count exceeds calibrated planner horizon; recalibrate or raise its explicit horizon")
        if tokens not in self._plans:
            remaining, chunks = tokens, []
            while remaining:
                size = self.first[remaining]
                if size <= 0 or size > remaining:
                    raise ValueError("invalid planner predecessor")
                chunks.append(size)
                remaining -= size
            _check_witness(chunks, self.choices, tokens, self.costs[tokens])
            self._plans[tokens] = Plan(tuple(chunks), self.costs[tokens])
        return self._plans[tokens]

    def certificate(self, tokens: int):
        plan = self.plan(tokens)
        certificate = {
            "tokens": tokens, "budget_bytes": self.budget_bytes,
            "choices": [dict(size=c.size, cost_ns=c.cost_ns, scratch_bytes=c.scratch_bytes)
                        for c in self.choices],
            "dp_cost_ns": list(self.costs[:tokens + 1]), "chunks": list(plan.chunks),
        }
        check_certificate(certificate)
        return certificate


def _check_lower_bound(table, choices, total):
    if len(table) != total + 1 or table[0] != 0:
        raise ValueError("certificate table length/base case is invalid")
    for value in table:
        _natural(value, "table cost")
    for n in range(total + 1):
        for choice in choices:
            if n + choice.size <= total and table[n + choice.size] > table[n] + choice.cost_ns:
                raise ValueError("certificate violates a Bellman lower-bound inequality")


def _check_witness(chunks, choices, total, bound):
    lookup = {choice.size: choice.cost_ns for choice in choices}
    for size in chunks:
        _natural(size, "witness size", positive=True)
        if size not in lookup:
            raise ValueError("witness uses an unmeasured or inadmissible size")
    if sum(chunks) != total:
        raise ValueError("witness does not cover the pending positions exactly")
    if sum(lookup[size] for size in chunks) != bound:
        raise ValueError("witness does not attain the certified lower bound")


def check_certificate(certificate):
    """Check a lower bound for every admissible edge and an attaining witness.

    This independent check does not re-run the minimizing recurrence. A valid
    table lower-bounds every partition cost by telescoping its inequalities;
    the exact-cover witness attains that lower bound.
    """
    total = _natural(certificate["tokens"], "tokens")
    budget = _natural(certificate["budget_bytes"], "budget_bytes")
    choices = [Choice(**entry) for entry in certificate["choices"]]
    if not choices or len({c.size for c in choices}) != len(choices):
        raise ValueError("certificate choices must be nonempty and unique")
    if any(c.scratch_bytes > budget for c in choices):
        raise ValueError("certificate includes a choice outside its budget")
    table = certificate["dp_cost_ns"]
    _check_lower_bound(table, choices, total)
    _check_witness(certificate["chunks"], choices, total, table[total])
    return True


def runtime_signature(model):
    """Strict calibration binding, excluding volatile clocks (reported separately)."""
    import torch
    import transformers
    parameter = next(model.parameters())
    device = parameter.device
    identity = getattr(model, "_frozen_skip_identity", None)
    if identity is None:
        raise ValueError("profile use requires model identity from the pinned experiment loader")
    if any(p.requires_grad for p in model.parameters()) or model.training:
        raise ValueError("profiled K/V requires the frozen evaluation backbone")
    if device.type == "cuda":
        hardware = {"name": torch.cuda.get_device_name(device),
                    "capability": list(torch.cuda.get_device_capability(device))}
    else:
        lines = Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []
        names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
        hardware = {"name": names[0] if names else "unknown"}
        hardware["capability"] = torch.backends.cpu.get_cpu_capability()
    specs = []
    for layer in model.model.layers[1:-1]:
        attn = layer.self_attn
        specs.append({"k_shape": list(attn.k_proj.weight.shape),
                      "v_shape": list(attn.v_proj.weight.shape),
                      "head_dim": attn.head_dim,
                      "input_norm_eps": layer.input_layernorm.variance_epsilon,
                      "key_norm_eps": attn.k_norm.variance_epsilon})
    return {
        "identity": identity, "torch": torch.__version__, "transformers": transformers.__version__,
        "device": str(device), "dtype": str(parameter.dtype), "hardware": hardware,
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "cuda_version": torch.version.cuda,
        "torch_build_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        "batch": 1,
        "saved_input_layout": "one contiguous (1,1,hidden) clone per position",
        "output_layout": "contiguous (1,kv_heads,pending,head_dim) copy destination",
        "cache": "transformers.DynamicCache full_attention",
        "autocast_enabled": torch.is_autocast_enabled(device.type),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "attention_backend": getattr(model.config, "_attn_implementation", None),
        "rope_type": getattr(model.model.rotary_emb, "rope_type", "default"),
        "layer_specs": specs,
        "executor_sha256": hashlib.sha256(Path(__file__).with_name("qwen3_reference.py").read_bytes()).hexdigest(),
        "kernel_contract": KERNEL_CONTRACT,
    }


class BoundKVPlanner:
    """Validated per-layer profiles plus precomputed plans for one model instance."""

    def __init__(self, profile, model, *, budget_bytes=None, max_tokens=128,
                 max_chunk_size=128, objective="mean"):
        if profile.get("schema_version") != PROFILE_SCHEMA or profile.get("kernel_contract") != KERNEL_CONTRACT:
            raise ValueError("unsupported K/V calibration profile schema/kernel contract")
        if objective not in {"mean", "p90"}:
            raise ValueError("objective must be mean or p90 (sum of empirical per-chunk costs)")
        actual = runtime_signature(model)
        if actual["autocast_enabled"]:
            raise ValueError("profiled projection currently requires autocast disabled")
        if profile.get("runtime") != actual:
            different = [key for key in actual if profile.get("runtime", {}).get(key) != actual[key]]
            raise ValueError("calibration/runtime mismatch: " + ", ".join(different))
        layers = profile.get("layers", [])
        expected = set(range(1, len(model.model.layers) - 1))
        if len(layers) != len(expected) or {layer["layer_index"] for layer in layers} != expected:
            raise ValueError("profile must cover each intermediate layer exactly once")
        self.profile_sha256 = hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.model = weakref.ref(model)
        self.signature = actual
        self.objective = objective
        self.max_tokens = max_tokens
        self.max_chunk_size = _natural(max_chunk_size, "max_chunk_size", positive=True)
        self.planners = {}
        for layer in layers:
            choices = [Choice(row["size"], row[f"{objective}_ns"], row["scratch_bytes"])
                       for row in layer["choices"] if row.get("numerical_pass") is True
                       and row["size"] <= self.max_chunk_size]
            if not choices:
                raise ValueError("layer has no numerically admitted choices")
            limit = max(c.scratch_bytes for c in choices) if budget_bytes is None else budget_bytes
            self.planners[layer["layer_index"]] = ChunkPlanner(
                choices, budget_bytes=limit, max_tokens=max_tokens)

    def assert_bound(self, model):
        if self.model() is not model:
            raise ValueError("planner is bound to a different model instance")
        if runtime_signature(model) != self.signature:
            raise ValueError("runtime changed since calibration binding")

    def plan(self, layer_index, tokens):
        return self.planners[layer_index].plan(tokens)

    def metadata(self):
        return {"profile_sha256": self.profile_sha256, "objective": self.objective,
                "max_tokens": self.max_tokens, "kernel_contract": KERNEL_CONTRACT,
                "max_chunk_size": self.max_chunk_size,
                "budgets_bytes": {str(index): planner.budget_bytes for index, planner in self.planners.items()},
                "optimality_scope": "additive integer calibrated-cost table only; not true runtime or total memory"}


def load_bound_planner(path, model, **kwargs):
    return BoundKVPlanner(json.loads(Path(path).read_text()), model, **kwargs)
