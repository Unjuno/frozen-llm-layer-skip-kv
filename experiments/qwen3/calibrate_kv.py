"""Calibrate the actual deferred K/V pack/norm/project/RoPE/output-copy path.

Inputs come from an actual all-OFF decode trajectory, not random residuals.
Costs are rounded mean wall-clock nanoseconds; empirical per-chunk quantiles
are diagnostic statistics, and their sum is NOT a total-latency quantile.
The shared full-prefix output allocation and final cache append are excluded.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time

# Apply before importing torch; explicit caller settings remain authoritative.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
from transformers import DynamicCache

from frozen_skip.kv_planner import (
    BoundKVPlanner, KERNEL_CONTRACT, PROFILE_SCHEMA, runtime_signature,
)
from frozen_skip.qwen3_reference import Qwen3ReferenceRouter

if __package__:
    from .bench_pooled_kv import cpu_details, difference, percentile, positive_ints
    from .run import load_model, replay_tokens, save_json, sync
else:
    from bench_pooled_kv import cpu_details, difference, percentile, positive_ints
    from run import load_model, replay_tokens, save_json, sync


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_CONTRACT = "qwen3_eager_visible_tensor_allocation_sum_v1"


def default_tolerance(dtype):
    """The existing reference gate; calibration has no tolerance override."""
    return 5e-2 if dtype in (torch.float16, torch.bfloat16) else 2e-4


def timing_summary_ns(values):
    if not values or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values):
        raise ValueError("timings must be nonnegative integer nanoseconds")
    return {
        "mean_ns": round(statistics.mean(values)),
        "median_ns": round(statistics.median(values)),
        "p10_ns": round(percentile(values, 0.1)),
        "p90_ns": round(percentile(values, 0.9)),
        "min_ns": min(values), "max_ns": max(values),
        "raw_ns": list(values), "trials": len(values),
    }


def source_metadata():
    paths = [Path(__file__).resolve(), ROOT / "src/frozen_skip/qwen3_reference.py",
             ROOT / "src/frozen_skip/kv_planner.py", ROOT / "experiments/qwen3/run.py",
             ROOT / "experiments/qwen3/bench_pooled_kv.py"]
    result = {"file_sha256": {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths}}
    try:
        result["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        result["worktree_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        result.update(commit=None, worktree_dirty=None)
    return result


def clock_metadata(device):
    result = cpu_details()
    result.update(gpu_clock_locked=False, gpu_clock_snapshot=None,
                  gpu_clock_note="uncontrolled; snapshots do not establish clocks during trials")
    if device.type == "cuda":
        try:
            query = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,clocks.current.sm,clocks.current.memory,temperature.gpu",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                timeout=5, check=False)
            if query.returncode == 0:
                result["gpu_clock_snapshot"] = {
                    "columns": ["name", "sm_MHz", "memory_MHz", "temperature_C"],
                    "rows": query.stdout.strip().splitlines()}
        except (OSError, subprocess.TimeoutExpired):
            pass
    return result


def workspace_model(model, layer_index, size):
    """Conservative sum of visible tensor allocations, not total/peak RAM.

    Dimensions: size=token count, d=residual width, k/v=projection widths,
    h=head width, g=KV head count, b=bytes per model element. FP32 norm/RoPE
    intermediates use four bytes; position IDs use eight. Summing all explicit
    allocations overcounts overlapping lifetimes and casts that alias inputs.
    Views add no storage. copy_ writes into an already allocated final buffer.

    Source basis: pinned Qwen3RMSNorm.forward, Qwen3RotaryEmbedding.forward,
    and Qwen3ReferenceRouter._project_kv/_project_pending_chunk. Backend-private
    GEMM/reduction workspace and allocator overhead are deliberately outside
    this tensor-only model; hence it is NOT a hard device-memory guarantee.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("size must be a positive integer")
    layer = model.model.layers[layer_index]
    attn = layer.self_attn
    d, k, v, h = (model.config.hidden_size, attn.k_proj.out_features,
                  attn.v_proj.out_features, attn.head_dim)
    b = attn.k_proj.weight.element_size()
    if k != v or k % h or h % 2:
        raise ValueError("workspace contract requires equal K/V widths and even head width")
    g = k // h
    # RMSNorm: float cast, square, normalized product; mean/epsilon/rsqrt;
    # cast back and weight product. Conservatively count even aliasing casts.
    components = {
        "packed_hidden": size * d * b if size > 1 else 0,
        "packed_position_ids": size * 8 if size > 1 else 0,
        "input_norm_f32": (3 * size * d + 3 * size) * 4,
        "input_norm_model_dtype": 2 * size * d * b,
        "key_projection": size * k * b,
        "key_norm_f32": (3 * size * k + 3 * size * g) * 4,
        "key_norm_model_dtype": 2 * size * k * b,
        "value_projection": size * v * b,
        # inv_freq cast/device copy allowance, positions cast, matmul output,
        # duplicated phase, cos/sin and their attention-scaling products.
        "rotary_f32": (2 * h + size + size * (h // 2) + 5 * size * h) * 4,
        "rotary_cast_outputs": 2 * size * h * b,
        # k*cos, -first_half, rotate-half cat, rotated*sin, final addition.
        "rotary_key_products": (4 * size * k + size * (k // 2)) * b,
    }
    return {
        "contract": WORKSPACE_CONTRACT,
        "scratch_bytes": sum(components.values()),
        "components_bytes": components,
        "dimensions": {"tokens": size, "hidden_width": d, "key_width": k,
                       "value_width": v, "head_width": h, "kv_heads": g,
                       "model_element_bytes": b, "norm_element_bytes": 4,
                       "position_element_bytes": 8},
    }


@torch.no_grad()
def collect_pending_inputs(model, prompt, count, *, tap="post_residual", routing="layerwise"):
    """Return private actual skip-path inputs; native prefill remains unconditional."""
    if count < 1:
        raise ValueError("count must be positive")
    tokens = replay_tokens(model, prompt, count)
    cache = DynamicCache(config=model.config)
    model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
    router = Qwen3ReferenceRouter(model, mode="batched", tap=tap, routing=routing)
    with router:
        for token in tokens:
            router.begin_decode([False] * router.n_middle)
            model(input_ids=torch.tensor([[token]], device=prompt.device),
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
            router.end_decode()
    if any(len(rows) != count for rows in router.pending.values()):
        raise RuntimeError("all-OFF collection did not retain every pending row")
    return router, {
        "kind": "actual_all_off_decode", "prompt_tokens": int(prompt.shape[1]),
        "decode_tokens": count,
        "prompt_token_sha256": hashlib.sha256(json.dumps(prompt.tolist()).encode()).hexdigest(),
        "replay_token_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "collection_stats": router.stats_dict(),
        "data_scope": "one controlled all-OFF trajectory; not representative of all learned routes",
    }


@torch.no_grad()
def rowwise_reference(router, layer_index, rows):
    """Same individual-input projection shapes as lazy reconstruction, no append."""
    keys, values = [], []
    for row in rows:
        embeddings = router.model.model.rotary_emb(row.hidden, row.position_ids)
        key, value = router._project_kv(layer_index, row.hidden, embeddings)
        keys.append(key)
        values.append(value)
    return torch.cat(keys, dim=-2), torch.cat(values, dim=-2)


def numerical_error(reference, candidate):
    result = difference(reference, candidate)
    result["worst_location"] = None
    if result["same_shape"] and result["finite"] and reference.numel():
        delta = (candidate.double() - reference.double()).abs()
        flat = int(delta.reshape(-1).argmax().item())
        location = []
        for width in reversed(delta.shape):
            location.append(flat % width)
            flat //= width
        location.reverse()
        index = tuple(location)
        result["worst_location"] = {
            "index": location, "axes": ["batch", "kv_head", "position", "head_channel"],
            "reference": float(reference[index].item()),
            "candidate": float(candidate[index].item())}
    return result


@torch.no_grad()
def calibrate(model, prompt, *, sizes=tuple(range(1, 17)), warmups=2, repeats=11,
              seed=20261205, output_capacity=None, tap="post_residual", routing="layerwise"):
    sizes = sorted(sizes)
    if (not sizes or 1 not in sizes or len(set(sizes)) != len(sizes)
            or any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in sizes)):
        raise ValueError("sizes must be distinct positive integers including one")
    if warmups < 0 or repeats < 7:
        raise ValueError("warmups >= 0 and repeats >= 7 are required")
    capacity = max(sizes) if output_capacity is None else output_capacity
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < max(sizes):
        raise ValueError("output_capacity must be an integer at least the largest measured size")
    signature = runtime_signature(model)
    if signature["autocast_enabled"]:
        raise ValueError("calibration requires autocast disabled")
    device = next(model.parameters()).device
    tolerance = default_tolerance(next(model.parameters()).dtype)
    source = source_metadata()
    clocks_before = clock_metadata(device)
    router, inputs = collect_pending_inputs(model, prompt, max(sizes), tap=tap, routing=routing)
    layers = []
    for layer_index, rows in router.pending.items():
        attn = model.model.layers[layer_index].self_attn
        shape = (1, attn.k_proj.out_features // attn.head_dim, capacity, attn.head_dim)
        keys, values = rows[0].hidden.new_empty(shape), rows[0].hidden.new_empty(shape)
        ref_keys, ref_values = rowwise_reference(router, layer_index, rows)
        choices = {}
        for size in sizes:
            router._project_pending_into(layer_index, rows[:size], keys, values, 0)
            errors = {"key": numerical_error(ref_keys[:, :, :size, :], keys[:, :, :size, :]),
                      "value": numerical_error(ref_values[:, :, :size, :], values[:, :, :size, :])}
            passed = all(error["same_shape"] and error["finite"] and error["max_abs"] <= tolerance
                         for error in errors.values())
            workspace = workspace_model(model, layer_index, size)
            choices[size] = {"size": size, "numerical_pass": passed,
                             "absolute_tolerance": tolerance, "relative_tolerance": 0.0,
                             "numerical_error": errors, **workspace}
        # Keep numeric-reference tensors out of the measurement working set.
        del ref_keys, ref_values
        rng = random.Random(seed + layer_index * 1009)
        raw = {size: [] for size in sizes}
        orders = []
        for measured, rounds in ((False, warmups), (True, repeats)):
            for _ in range(rounds):
                order = list(sizes)
                rng.shuffle(order)
                if measured:
                    orders.append(order)
                for size in order:
                    sync(device)
                    start = time.perf_counter_ns()
                    # The identical executor function includes actual packing,
                    # norms, both projections, RoPE, and preallocated copy_.
                    router._project_pending_into(layer_index, rows[:size], keys, values, 0)
                    sync(device)
                    elapsed = time.perf_counter_ns() - start
                    if measured:
                        raw[size].append(elapsed)
        for size in sizes:
            choices[size].update(timing_summary_ns(raw[size]))
        layers.append({"layer_index": layer_index, "choices": list(choices.values()),
                       "measured_size_orders": orders,
                       "output_shape": list(shape), "output_strides": list(keys.stride())})
    if runtime_signature(model) != signature:
        raise RuntimeError("runtime/source changed during calibration; discard and recalibrate")
    all_passed = all(row["numerical_pass"] for layer in layers for row in layer["choices"])
    bindable = all(any(row["size"] == 1 and row["numerical_pass"] for row in layer["choices"])
                   for layer in layers)
    return {
        "schema_version": PROFILE_SCHEMA, "kernel_contract": KERNEL_CONTRACT,
        "status": ("PASS_NUMERICAL_ADMISSION" if all_passed else
                   "PARTIAL_NUMERICAL_ADMISSION" if bindable else "FAIL_SIZE_ONE_ADMISSION"),
        "bindable": bindable, "runtime": signature, "layers": layers,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "os": platform.platform(),
                        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                        "clock_before": clocks_before, "clock_after": clock_metadata(device)},
        "source": source, "inputs": inputs,
        "calibration": {"sizes": sizes, "warmups_per_size": warmups, "repeats_per_size": repeats,
                        "seed": seed, "output_capacity": capacity, "output_start": 0,
                        "tap": tap, "routing": routing, "batch_requests": 1,
                        "timer": "perf_counter_ns; CUDA synchronize before/after each call",
                        "timer_resolution_seconds": time.get_clock_info("perf_counter").resolution,
                        "objective": "rounded mean_ns; sum is an additive expected-cost surrogate",
                        "p90_scope": "sum of empirical per-chunk p90_ns is NOT the total-flush p90",
                        "timing_scope": "input packing, norm, K/V projection, K norm, RoPE, final output copy",
                        "excluded_timing": ["model loading", "native prefill", "pending-input saving",
                                            "common full-prefix output allocation", "single final cache append",
                                            "planner lookup", "outer flush bookkeeping"],
                        "cost_assumption": "conditional mean invariant across chunk order/offset/full-prefix layout; validate on held-out flushes"},
        "workspace": {
            "contract": WORKSPACE_CONTRACT,
            "scope": "sum of explicit eager tensor allocations per chunk; NOT total/peak RAM or VRAM",
            "basis": "pinned Qwen3 RMSNorm/RotaryEmbedding and executor sources; aliases/lifetimes conservatively overcounted",
            "excluded": ["model weights", "retained pending snapshots and metadata", "full-prefix output buffers",
                         "old/new cache during append", "backend-private kernel workspace",
                         "allocator reserve/fragmentation", "Python objects", "numeric audit buffers"],
            "hard_device_memory_guarantee": False},
        "uncertainty": "finite trials, timer overhead, uncontrolled clocks, OS/allocator/cache state; empirical p10/p90 are spreads, not confidence intervals",
        "claim_scope": "per-layer candidate numerical admission and measured surrogate costs on one all-OFF trajectory; no speedup or task-quality claim",
    }


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="synthetic")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--prompt", default="Reply with one integer only. What is 3 + 4?")
    parser.add_argument("--max-size", type=int, default=16, help="Measure all integer sizes from 1 through this size")
    parser.add_argument("--sizes", type=positive_ints, default=None,
                        help="Explicit sparse alternative to --max-size; must contain 1")
    parser.add_argument("--output-capacity", type=int, default=None,
                        help="Preallocated output rows; default largest measured size; full output allocation is untimed")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--tap", choices=["pre_residual", "post_residual"], default="post_residual")
    parser.add_argument("--routing", choices=["layerwise", "early_global"], default="layerwise")
    parser.add_argument("--output", default="results/kv_calibration.json")
    parser.add_argument("--certificate-output", default=None)
    parser.add_argument("--certificate-layer", type=int, default=1)
    parser.add_argument("--certificate-tokens", type=int, default=32)
    parser.add_argument("--budget-bytes", type=int, default=None,
                        help="Certificate-only budget for the stated visible-tensor workspace model")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.max_size < 1 or args.threads < 1 or args.warmup < 0 or args.repeat < 7:
        parser.error("max-size, threads >= 1; warmup >= 0; repeat >= 7 required")
    sizes = args.sizes if args.sizes is not None else list(range(1, args.max_size + 1))
    if 1 not in sizes:
        parser.error("measured sizes must include 1")
    if args.output_capacity is not None and args.output_capacity < max(sizes):
        parser.error("output-capacity must cover the largest measured size")
    if args.certificate_tokens < 1 or args.certificate_layer < 1:
        parser.error("certificate tokens/layer must be positive")
    if args.budget_bytes is not None and args.budget_bytes < 0:
        parser.error("budget-bytes must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    model, _, prompt, _, _, _ = load_model(args)
    profile = calibrate(model, prompt, sizes=sizes, warmups=args.warmup,
                        repeats=args.repeat, seed=args.seed, output_capacity=args.output_capacity,
                        tap=args.tap, routing=args.routing)
    profile["configuration"] = vars(args)
    save_json(args.output, profile)
    if args.certificate_output and profile["bindable"]:
        planner = BoundKVPlanner(profile, model, budget_bytes=args.budget_bytes,
                                 max_tokens=args.certificate_tokens, max_chunk_size=max(sizes))
        if args.certificate_layer not in planner.planners:
            parser.error("certificate-layer must be an intermediate decoder layer")
        certificate = planner.planners[args.certificate_layer].certificate(args.certificate_tokens)
        certificate["provenance"] = {"layer_index": args.certificate_layer,
                                     "profile_sha256": planner.profile_sha256,
                                     "scope": "exact optimum in this integer measured-cost table only"}
        save_json(args.certificate_output, certificate)
    return 0 if profile["bindable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
