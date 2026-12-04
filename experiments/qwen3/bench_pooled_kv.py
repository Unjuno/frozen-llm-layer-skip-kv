"""Compare complete decode execution with deferred K/V batching.

Each workload repeatedly skips every intermediate layer, resumes it after a
declared backlog, and leaves an unused tail. This is a controlled stress test,
not a learned routing policy or a task-quality evaluation. Timings include
input saving, reconstruction, norms, RoPE, cache writes, routing probes and
Python dispatch; native prompt prefill and model loading are excluded.

The unchanged per-position reference tolerance is checked separately from the
batched tolerance. Failed numerical comparisons remain in the report, but are
never labelled a validated speedup. No GPU claim is made by a CPU run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess

import torch
from transformers import DynamicCache

from frozen_skip.qwen3_reference import Qwen3ReferenceRouter, make_mask_head
if __package__:
    from .run import load_model, metadata, replay_tokens, run_fixed, save_json
else:
    from run import load_model, metadata, replay_tokens, run_fixed, save_json


ROOT = Path(__file__).resolve().parents[2]
MODES = ("eager", "lazy", "batched")


def positive_ints(value):
    try:
        values = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("backlogs must be comma-separated integers") from exc
    if not values or any(item < 1 for item in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("backlogs must be distinct positive integers")
    return values


def burst_masks(n_middle, backlog, cycles, tail):
    """Fixed OFF bursts with a real ON consumer after every burst."""
    if n_middle < 1 or backlog < 1 or cycles < 1 or tail < 0:
        raise ValueError("Require layers, backlog, cycles >= 1 and tail >= 0")
    masks = []
    for _ in range(cycles):
        masks.extend([[False] * n_middle for _ in range(backlog)])
        masks.append([True] * n_middle)
    masks.extend([[False] * n_middle for _ in range(tail)])
    return masks


def interleaved_orders(seed, rounds):
    rng = random.Random(seed)
    result = []
    for _ in range(rounds):
        modes = list(MODES)
        rng.shuffle(modes)
        result.append(modes)
    return result


def percentile(values, quantile):
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def timing_summary(values):
    return {"median_s": statistics.median(values),
            "p10_s": percentile(values, 0.1), "p90_s": percentile(values, 0.9),
            "min_s": min(values), "max_s": max(values),
            "trials": len(values), "raw_wall_seconds": values}


def difference(reference, candidate):
    """Absolute gate plus finite relative diagnostics; never use relative as a pass."""
    if reference.shape != candidate.shape:
        return {"same_shape": False, "finite": False,
                "reference_shape": list(reference.shape),
                "candidate_shape": list(candidate.shape),
                "max_abs": None, "relative_l2": None, "rms_abs": None}
    ref, actual = reference.double(), candidate.double()
    finite = bool(torch.isfinite(ref).all() and torch.isfinite(actual).all())
    if not finite:
        return {"same_shape": True, "finite": False, "max_abs": None,
                "relative_l2": None, "rms_abs": None}
    delta = actual - ref
    norm = float(torch.linalg.vector_norm(ref))
    delta_norm = float(torch.linalg.vector_norm(delta))
    return {"same_shape": True, "finite": True,
            "max_abs": float(delta.abs().max()) if delta.numel() else 0.0,
            "relative_l2": delta_norm / max(norm, torch.finfo(torch.float64).eps),
            "rms_abs": delta_norm / math.sqrt(max(1, delta.numel()))}


def audit_replay(model, prompt, tokens, masks, mode, head, args):
    """Untimed replay retaining materialized caches for an independent audit."""
    cache = DynamicCache(config=model.config)
    outputs = []
    with torch.no_grad():
        model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
        router = Qwen3ReferenceRouter(
            model, head=head, mode=mode, tap=args.tap, routing=args.routing,
            deterministic=True, kv_chunk_size=args.kv_chunk_size)
        with router:
            for token, mask in zip(tokens, masks):
                router.begin_decode(mask)
                out = model(input_ids=torch.tensor([[token]], device=prompt.device),
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
                router.end_decode()
                outputs.append(out.logits[:, -1, :].detach().float().cpu())
    return {"logits": torch.stack(outputs), "stats": router.stats_dict(),
            "cache": [(layer.keys.detach().float().cpu(),
                       layer.values.detach().float().cpu()) for layer in cache.layers]}


def compare_replays(reference, candidate, expected_lengths, expected_pending, tolerance):
    logit_error = difference(reference["logits"], candidate["logits"])
    cache_errors = []
    actual_lengths = []
    if len(reference["cache"]) != len(candidate["cache"]):
        raise ValueError("Compared replays have different decoder layer counts")
    for layer_index, ((reference_k, reference_v), (candidate_k, candidate_v)) in enumerate(
            zip(reference["cache"], candidate["cache"])):
        expected_length = expected_lengths[layer_index]
        actual_lengths.append(int(candidate_k.shape[-2]))
        cache_errors.append({
            "layer": layer_index, "expected_length": expected_length,
            "actual_key_length": int(candidate_k.shape[-2]),
            "actual_value_length": int(candidate_v.shape[-2]),
            "key": difference(reference_k[..., :expected_length, :], candidate_k),
            "value": difference(reference_v[..., :expected_length, :], candidate_v)})
    pending_ok = candidate["stats"].get("pending_positions_at_end") == expected_pending
    lengths_ok = (actual_lengths == expected_lengths and all(
        row["actual_value_length"] == row["expected_length"] for row in cache_errors))
    errors = [logit_error] + [row[name] for row in cache_errors for name in ("key", "value")]
    numeric_ok = all(error["same_shape"] and error["finite"]
                     and error["max_abs"] <= tolerance for error in errors)
    masks_ok = (reference["stats"]["executed_masks"] == candidate["stats"]["executed_masks"])
    cache_maxima = [row[name]["max_abs"] for row in cache_errors for name in ("key", "value")]
    return {
        "pass": bool(numeric_ok and pending_ok and lengths_ok and masks_ok),
        "absolute_tolerance": tolerance, "relative_tolerance": 0.0,
        "logits": logit_error, "cache": cache_errors,
        "max_abs_cache": (max(cache_maxima) if all(value is not None for value in cache_maxima)
                          else None),
        "cache_lengths_pass": lengths_ok, "pending_pass": pending_ok,
        "expected_pending": expected_pending,
        "actual_pending": candidate["stats"].get("pending_positions_at_end"),
        "masks_match": masks_ok,
        "argmax_agreement": (float((reference["logits"].argmax(-1)
                                   == candidate["logits"].argmax(-1)).float().mean())
                             if logit_error["same_shape"] and logit_error["finite"] else None),
    }


def cpu_details():
    result = {"cpu_model": None, "cpu_clock_locked": False,
              "cpu_clock_note": "uncontrolled; snapshot frequencies do not describe all trials"}
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        models = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
        clocks = [float(line.split(":", 1)[1]) for line in lines if line.startswith("cpu MHz")]
        result["cpu_model"] = models[0] if models else None
        if clocks:
            result["cpu_mhz_snapshot"] = {"median": statistics.median(clocks),
                                          "min": min(clocks), "max": max(clocks)}
    except (OSError, ValueError):
        pass
    return result


def source_details():
    paths = [Path(__file__).resolve(), ROOT / "src/frozen_skip/qwen3_reference.py",
             ROOT / "experiments/qwen3/run.py"]
    result = {"file_sha256": {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    try:
        result["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        result["worktree_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        result.update(commit=None, worktree_dirty=None)
    return result


def compact_stats(stats):
    return {key: value for key, value in stats.items() if key != "executed_masks"}


def benchmark_case(model, prompt, head, device, dtype, args, backlog, case_index):
    n_middle = len(model.model.layers) - 2
    masks = burst_masks(n_middle, backlog, args.cycles, args.tail)
    tokens = replay_tokens(model, prompt, len(masks))
    audits = {mode: audit_replay(model, prompt, tokens, masks, mode, head, args) for mode in MODES}
    reference_tolerance = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 2e-4
    batched_tolerance = args.tolerance if args.tolerance is not None else reference_tolerance
    prompt_length, full_length = prompt.shape[1], prompt.shape[1] + len(tokens)
    expected_lengths = [full_length] + [full_length - args.tail] * n_middle + [full_length]
    expected_pending = args.tail * n_middle
    comparisons = {
        "lazy_vs_eager": compare_replays(audits["eager"], audits["lazy"], expected_lengths,
                                          expected_pending, reference_tolerance),
        "batched_vs_eager": compare_replays(audits["eager"], audits["batched"], expected_lengths,
                                             expected_pending, batched_tolerance)}
    numeric_pass = all(row["pass"] for row in comparisons.values())
    # Cache/Logit tensors are diagnostic-only and are not retained during timing.
    audit_stats = {mode: compact_stats(audits[mode]["stats"]) for mode in MODES}
    del audits
    warmup_orders = interleaved_orders(args.seed + case_index * 1009, args.warmup)
    measured_orders = interleaved_orders(args.seed + case_index * 1009 + 1, args.repeat)
    times = {mode: [] for mode in MODES}
    measured_stats = {}
    peak_cuda_bytes = {mode: [] for mode in MODES}
    for measured, orders in ((False, warmup_orders), (True, measured_orders)):
        for order in orders:
            for mode in order:
                if device.type == "cuda" and measured:
                    torch.cuda.reset_peak_memory_stats(device)
                _, stats = run_fixed(
                    model, prompt, tokens, masks, mode=mode, head=head, head_probe=True,
                    measure=True, tap=args.tap, routing=args.routing, kv_chunk_size=args.kv_chunk_size)
                if measured:
                    times[mode].append(stats["decode_wall_seconds"])
                    measured_stats[mode] = compact_stats(stats)
                    if device.type == "cuda":
                        peak_cuda_bytes[mode].append(torch.cuda.max_memory_allocated(device))
    observed = {baseline: [a / b for a, b in zip(times[baseline], times["batched"])]
                for baseline in ("eager", "lazy")}
    ratios = {baseline: {"median": statistics.median(values),
                         "p10": percentile(values, 0.1), "p90": percentile(values, 0.9),
                         "raw_paired_ratios": values} for baseline, values in observed.items()}
    return {
        "backlog_per_resume": backlog, "cycles": args.cycles, "unused_tail": args.tail,
        "prompt_tokens": prompt_length, "decode_tokens": len(tokens),
        "mask_pattern": "all intermediate layers OFF for backlog tokens, then ON; repeat; OFF tail",
        "mask_sha256": hashlib.sha256(json.dumps(masks).encode()).hexdigest(),
        "replay_token_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "expected_reconstructed_positions": args.cycles * backlog * n_middle,
        "expected_pending_positions": expected_pending,
        "numerical_status": "PASS" if numeric_pass else "FAIL",
        "numerical_comparisons": comparisons,
        "timing_scope": "decode including saving, norm, RoPE, materialization, cache writes and routing probes; excludes prefill/load",
        "timings": {mode: timing_summary(times[mode]) for mode in MODES},
        "observed_baseline_over_batched_ratios": ratios,
        "validated_baseline_over_batched_ratios": ratios if numeric_pass else None,
        "ratio_interpretation": "greater than 1 means batched was faster; no validated ratio when numerical gate fails",
        "warmup_orders": warmup_orders, "measured_orders": measured_orders,
        "audit_stats": audit_stats, "last_measured_stats": measured_stats,
        "cuda_peak_allocated_bytes": peak_cuda_bytes if device.type == "cuda" else None,
    }


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="synthetic")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--prompt", default="Reply with one integer only. What is 3 + 4?")
    parser.add_argument("--tap", choices=["pre_residual", "post_residual"], default="post_residual")
    parser.add_argument("--routing", choices=["layerwise", "early_global"], default="layerwise")
    parser.add_argument("--backlogs", type=positive_ints, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--tail", type=int, default=2)
    parser.add_argument("--kv-chunk-size", type=int, default=128,
                        help="Maximum positions per batched projection, not a total pending-memory bound")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--tolerance", type=float, default=None,
                        help="Explicit absolute tolerance for batched only; per-position reference gate is unchanged")
    parser.add_argument("--output", default="results/pooled_kv_benchmark.json")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.cycles < 1 or args.tail < 0 or args.kv_chunk_size < 1 or args.threads < 1:
        parser.error("cycles, kv-chunk-size, threads >= 1 and tail >= 0 required")
    if args.warmup < 0 or args.repeat < 2:
        parser.error("warmup >= 0 and repeat >= 2 required")
    if args.tolerance is not None and (not math.isfinite(args.tolerance) or args.tolerance < 0):
        parser.error("tolerance must be finite and nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, _, prompt, revision, device, dtype = load_model(args)
    head = make_mask_head(model.config.hidden_size, len(model.model.layers), routing=args.routing).to(
        device=device, dtype=torch.float32)
    for parameter in head.parameters():
        parameter.requires_grad_(False)
    metadata_args = copy.copy(args)
    metadata_args.decode_steps = max(args.cycles * (value + 1) + args.tail for value in args.backlogs)
    metadata_args.kv_mode = "batched"
    environment = metadata(model, metadata_args, revision, device, dtype)
    environment.update(cpu_details())
    environment.update(compared_kv_modes=list(MODES), kv_chunk_size=args.kv_chunk_size,
                       gpu_clock_locked=False,
                       gpu_clock_note="not locked or sampled; use external clock control for GPU claims")
    rows = []
    for index, backlog in enumerate(args.backlogs):
        rows.append(benchmark_case(model, prompt, head, device, dtype, args, backlog, index))
    passed = all(row["numerical_status"] == "PASS" for row in rows)
    result = {
        "status": "PASS_NUMERIC_AND_MEASURED" if passed else "FAIL_NUMERIC_WITH_DIAGNOSTIC_TIMINGS",
        "execution_kind": "CPU" if device.type == "cpu" else "GPU",
        "environment": environment, "source": source_details(),
        "configuration": vars(args), "rows": rows,
        "uncertainty": "Unfixed clocks, OS load, allocator/kernel warmup and finite repetitions; p10/p90 are empirical trial spreads, not confidence intervals.",
        "claim_scope": "Fixed replay and forced burst masks on the declared model/device only. Not task quality, learned policy, serving throughput or cross-device speed.",
    }
    save_json(args.output, result)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
