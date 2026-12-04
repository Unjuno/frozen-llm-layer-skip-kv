"""Held-out fixed-mask replay: lazy, fixed batched, and calibrated K/V plans.

Calibration and this validation are separate runs. All modes replay identical
tokens/masks and compare completed caches and logits. Decoder timing includes
saving, projection/output-copy, cache append, routing probes and Python dispatch;
native prefill, planner binding and model loading are excluded. This is not a
learned-policy quality benchmark, nor evidence of a GPU gain from a CPU run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
from transformers import DynamicCache

from frozen_skip.kv_planner import load_bound_planner
from frozen_skip.qwen3_reference import Qwen3ReferenceRouter, make_mask_head

if __package__:
    from .bench_pooled_kv import (
        burst_masks, compact_stats, compare_replays, percentile, positive_ints, timing_summary,
    )
    from .calibrate_kv import (
        clock_metadata, collect_pending_inputs, default_tolerance, source_metadata, timing_summary_ns,
    )
    from .run import load_model, replay_tokens, run_fixed, save_json, sync
else:
    from bench_pooled_kv import (
        burst_masks, compact_stats, compare_replays, percentile, positive_ints, timing_summary,
    )
    from calibrate_kv import (
        clock_metadata, collect_pending_inputs, default_tolerance, source_metadata, timing_summary_ns,
    )
    from run import load_model, replay_tokens, run_fixed, save_json, sync


MODES = ("lazy", "fixed_batched", "planned")


def performance_decision(fixed, planned, *, numerical_pass, seed, bootstrap_samples=2000):
    """Prespecified exploratory paired-bootstrap decision, no optional stopping."""
    if len(fixed) != len(planned) or len(fixed) < 7:
        raise ValueError("at least seven paired observations are required")
    ratios = [candidate / baseline for baseline, candidate in zip(fixed, planned)]
    rng = random.Random(seed)
    boot = [statistics.median(rng.choices(ratios, k=len(ratios)))
            for _ in range(bootstrap_samples)]
    low, high = percentile(boot, 0.025), percentile(boot, 0.975)
    status = ("INVALID_NUMERIC" if not numerical_pass else
              "PASS" if high < 0.95 else "FAIL" if low > 1.05 else "UNCERTAIN")
    return {
        "status": status, "estimand": "median paired planned/fixed-batched runtime ratio",
        "median": statistics.median(ratios), "bootstrap_95_interval": [low, high],
        "raw_paired_ratios": ratios, "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed, "paired_trials": len(ratios),
        "rule": "PASS if interval upper < 0.95; FAIL if lower > 1.05; otherwise UNCERTAIN; invalid on numeric failure",
        "uncertainty_scope": "exploratory percentile bootstrap; seven or few trials and correlated drift do not guarantee 95% coverage",
        "stopping_rule": "fixed prespecified repeat count; no optional early stopping",
    }


@torch.no_grad()
def flush_diagnostic(model, prompt, planner, backlog, args):
    """Measure only the held-out planned chunk loop, not full-replay residuals."""
    router, _ = collect_pending_inputs(model, prompt, backlog, tap=args.tap, routing=args.routing)
    index = args.flush_diagnostic_layer
    rows = router.pending[index]
    attn = model.model.layers[index].self_attn
    shape = (1, attn.k_proj.out_features // attn.head_dim, backlog, attn.head_dim)
    keys, values = rows[0].hidden.new_empty(shape), rows[0].hidden.new_empty(shape)
    plan = planner.plan(index, backlog)
    raw = []
    for measured, rounds in ((False, args.warmup), (True, args.repeat)):
        for _ in range(rounds):
            sync(prompt.device)
            begin = time.perf_counter_ns()
            start = 0
            for size in plan.chunks:
                router._project_pending_into(index, rows[start:start + size], keys, values, start)
                start += size
            sync(prompt.device)
            elapsed = time.perf_counter_ns() - begin
            if measured:
                raw.append(elapsed)
    observed = timing_summary_ns(raw)
    predicted = plan.predicted_cost_ns
    return {
        "layer_index": index, "backlog": backlog, "chunks": list(plan.chunks),
        "predicted_chunk_cost_ns": predicted, "observed_chunk_loop": observed,
        "mean_residual_ns": observed["mean_ns"] - predicted,
        "relative_mean_residual": observed["mean_ns"] / predicted - 1 if predicted else None,
        "output_shape": list(shape), "output_strides": list(keys.stride()),
        "scope": "held-out chunk loop with output copies and one start/end synchronization; excludes output allocation/cache append",
        "comparison_scope": ("mean measured loop versus sum calibrated mean costs" if planner.objective == "mean"
                             else "diagnostic mean versus sum per-chunk p90 costs; different estimands, not a quantile test"),
        "limitations": "conditional-cost drift, chunk interactions, changed output strides/offsets, launch overlap, loop and synchronization costs",
    }


def mode_options(mode, planner):
    if mode not in MODES:
        raise ValueError("unknown validation mode")
    return {"mode": "lazy" if mode == "lazy" else "batched",
            "kv_planner": planner if mode == "planned" else None}


def interleaved_orders(seed, rounds):
    rng = random.Random(seed)
    orders = []
    for _ in range(rounds):
        order = list(MODES)
        rng.shuffle(order)
        orders.append(order)
    return orders


@torch.no_grad()
def audit_replay(model, prompt, tokens, masks, mode, head, args, planner):
    cache = DynamicCache(config=model.config)
    model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
    router = Qwen3ReferenceRouter(model, head=head, tap=args.tap, routing=args.routing,
                                 deterministic=True, kv_chunk_size=args.kv_chunk_size,
                                 **mode_options(mode, planner))
    logits = []
    with router:
        for token, mask in zip(tokens, masks):
            router.begin_decode(mask)
            output = model(input_ids=torch.tensor([[token]], device=prompt.device),
                           past_key_values=cache, use_cache=True, logits_to_keep=1)
            router.end_decode()
            logits.append(output.logits[:, -1, :].detach().float().cpu())
    return {"logits": torch.stack(logits), "stats": router.stats_dict(),
            "cache": [(layer.keys.detach().float().cpu(), layer.values.detach().float().cpu())
                      for layer in cache.layers]}


def benchmark_case(model, prompt, head, args, planner, backlog, case_index):
    n_middle = len(model.model.layers) - 2
    device = prompt.device
    masks = burst_masks(n_middle, backlog, args.cycles, args.tail)
    tokens = replay_tokens(model, prompt, len(masks))
    audits = {mode: audit_replay(model, prompt, tokens, masks, mode, head, args, planner)
              for mode in MODES}
    full_length = prompt.shape[1] + len(tokens)
    lengths = [full_length] + [full_length - args.tail] * n_middle + [full_length]
    pending = args.tail * n_middle
    tolerance = default_tolerance(next(model.parameters()).dtype)
    comparisons = {
        f"{mode}_vs_lazy": compare_replays(audits["lazy"], audits[mode], lengths, pending, tolerance)
        for mode in ("fixed_batched", "planned")}
    passed = all(result["pass"] for result in comparisons.values())
    audit_stats = {mode: compact_stats(audit["stats"]) for mode, audit in audits.items()}
    del audits
    warmup_orders = interleaved_orders(args.seed + 1009 * case_index + 17, args.warmup)
    measured_orders = interleaved_orders(args.seed + 1009 * case_index + 19, args.repeat)
    times = {mode: [] for mode in MODES}
    cuda_peaks = {mode: [] for mode in MODES}
    last_stats = {}
    for measured, orders in ((False, warmup_orders), (True, measured_orders)):
        for order in orders:
            for mode in order:
                if measured and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                _, stats = run_fixed(
                    model, prompt, tokens, masks, head=head, head_probe=True,
                    tap=args.tap, routing=args.routing, measure=True,
                    kv_chunk_size=args.kv_chunk_size, **mode_options(mode, planner))
                if measured:
                    times[mode].append(stats["decode_wall_seconds"])
                    last_stats[mode] = compact_stats(stats)
                    if device.type == "cuda":
                        cuda_peaks[mode].append(torch.cuda.max_memory_allocated(device))
    ratios = {}
    for baseline in ("lazy", "fixed_batched"):
        values = [base / planned for base, planned in zip(times[baseline], times["planned"])]
        ratios[baseline] = {"median": statistics.median(values), "p10": percentile(values, 0.1),
                            "p90": percentile(values, 0.9), "raw_paired_ratios": values}
    return {
        "backlog_per_resume": backlog, "cycles": args.cycles, "unused_tail": args.tail,
        "prompt_tokens": int(prompt.shape[1]), "decode_tokens": len(tokens),
        "mask_sha256": hashlib.sha256(json.dumps(masks).encode()).hexdigest(),
        "replay_token_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "expected_reconstructed_positions": backlog * args.cycles * n_middle,
        "expected_pending_positions": pending,
        "numerical_status": "PASS" if passed else "FAIL", "numerical_comparisons": comparisons,
        "timing_scope": "whole decode replay including saving, projection, copy, cache append and head probes; excludes prefill/load/planner binding",
        "timings": {mode: {**timing_summary(values), "mean_s": statistics.mean(values)}
                    for mode, values in times.items()},
        "observed_baseline_over_planned_ratios": ratios,
        "validated_baseline_over_planned_ratios": ratios if passed else None,
        "ratio_interpretation": "greater than one means planned is faster on these observations; no validated ratio on numeric failure",
        "plans": {str(index): {"chunks": list(planner.plan(index, backlog).chunks),
                               "predicted_cost_ns": planner.plan(index, backlog).predicted_cost_ns}
                  for index in planner.planners},
        "predicted_cost_scope": "chunk-path sum only; not a whole replay prediction or whole replay quantile",
        "performance_decision": performance_decision(
            times["fixed_batched"], times["planned"], numerical_pass=passed,
            seed=args.seed + case_index * 1009 + 23),
        "flush_model_diagnostic": (flush_diagnostic(model, prompt, planner, backlog, args)
                                   if args.flush_diagnostics else None),
        "warmup_orders": warmup_orders, "measured_orders": measured_orders,
        "audit_stats": audit_stats, "last_measured_stats": last_stats,
        "cuda_peak_allocated_bytes": cuda_peaks if device.type == "cuda" else None,
    }


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--model", default="synthetic")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--prompt", default="Compute 8 minus 3. Reply with the number.",
                        help="Held-out prompt; synthetic loader has a fixed prompt (tokens shifted below)")
    parser.add_argument("--token-shift", type=int, default=11,
                        help="Shift noninitial prompt IDs within the vocabulary to differ from calibration, default 11")
    parser.add_argument("--backlogs", type=positive_ints, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--tail", type=int, default=2)
    parser.add_argument("--kv-chunk-size", type=int, default=128,
                        help="Fixed-batched comparator cap; also cap admitted planner choices")
    parser.add_argument("--budget-bytes", type=int, default=None,
                        help="Declared tensor-workspace budget; not a device peak-memory limit")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--objective", choices=["mean", "p90"], default="mean")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--flush-diagnostics", action="store_true",
                        help="Additionally time the held-out chunk loop at each requested backlog")
    parser.add_argument("--flush-diagnostic-layer", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--tap", choices=["pre_residual", "post_residual"], default="post_residual")
    parser.add_argument("--routing", choices=["layerwise", "early_global"], default="layerwise")
    parser.add_argument("--output", default="results/kv_planner_benchmark.json")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.cycles < 1 or args.tail < 0 or args.kv_chunk_size < 1 or args.threads < 1:
        parser.error("cycles, kv-chunk-size, threads >= 1 and tail >= 0 required")
    if args.warmup < 0 or args.repeat < 7:
        parser.error("warmup >= 0 and repeat >= 7 required")
    if args.max_tokens < max(args.backlogs):
        parser.error("max-tokens must cover all requested backlogs")
    if args.budget_bytes is not None and args.budget_bytes < 0:
        parser.error("budget-bytes must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    model, _, prompt, _, device, _ = load_model(args)
    if args.token_shift:
        prompt = prompt.clone()
        prompt[:, 1:] = (prompt[:, 1:] + args.token_shift) % model.config.vocab_size
    planner = load_bound_planner(args.profile, model, budget_bytes=args.budget_bytes,
                                 max_tokens=args.max_tokens, max_chunk_size=args.kv_chunk_size,
                                 objective=args.objective)
    if args.flush_diagnostic_layer not in planner.planners:
        parser.error("flush-diagnostic-layer must be an intermediate decoder layer")
    head = make_mask_head(model.config.hidden_size, len(model.model.layers), args.routing).to(
        device=device, dtype=torch.float32)
    head.requires_grad_(False)
    source = source_metadata()
    source["file_sha256"]["experiments/qwen3/bench_kv_planner.py"] = hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()
    clocks_before = clock_metadata(device)
    rows = [benchmark_case(model, prompt, head, args, planner, backlog, index)
            for index, backlog in enumerate(args.backlogs)]
    planner.assert_bound(model)
    passed = all(row["numerical_status"] == "PASS" for row in rows)
    result = {
        "status": "PASS_NUMERIC_AND_MEASURED" if passed else "FAIL_NUMERIC_WITH_DIAGNOSTIC_TIMINGS",
        "execution_kind": "CPU" if device.type == "cpu" else "GPU",
        "runtime": planner.signature, "planner": planner.metadata(),
        "configuration": vars(args), "source": source, "rows": rows,
        "held_out": {"calibration_timings_reused": False, "token_shift": args.token_shift,
                     "prompt_token_sha256": hashlib.sha256(json.dumps(prompt.tolist()).encode()).hexdigest(),
                     "scope": "new replay/timing observations; controlled forced masks, not held-out task quality"},
        "clock_before": clocks_before, "clock_after": clock_metadata(device),
        "uncertainty": "unfixed clocks, OS/allocator/kernel state, finite repetitions and correlated samples; p10/p90 are empirical spreads, not confidence intervals",
        "claim_scope": "observed fixed-mask decoder replays on the declared hardware only; no learned-policy/serving/quality guarantee",
    }
    save_json(args.output, result)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
