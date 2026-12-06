"""Runnable Qwen3 experiment entrypoint: verify, benchmark, and train.

Requires transformers==4.57.3 and a compatible PyTorch installation.
The default 'synthetic' model is random Qwen3 architecture, NOT pretrained.
All task-accuracy/speed claims require running a pinned real checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import json
import math
import platform
import random
import statistics
import time
from difflib import SequenceMatcher
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from transformers.utils import is_offline_mode

from frozen_skip.qwen3_reference import (
    Qwen3ReferenceRouter, initialize_mask_head, make_mask_head,
    ROUTING_MODES, LAYERWISE_ROUTING_MODES, HEAD_ARCHITECTURES, INPUT_FEATURES,
)
from frozen_skip.kv_planner import load_bound_planner
from frozen_skip.task_data import jsonl_bytes, check_task_rows, task_exact, generated_numeric_answer, numeric_answer, dataset_scope
from frozen_skip.training_state import ResumeState, source_signature
from frozen_skip.score_gradient import capture_score, combine_scores


KV_MODES = ("eager", "lazy", "batched")
LAZY_RECONSTRUCTIONS = {
    "eager": "not_applicable",
    "lazy": "per_position_reference",
    "batched": "batched_chunked",
}


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def nonnegative_finite_float(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return result


def add_kv_plan_arguments(parser):
    parser.add_argument("--kv-plan-profile", default=None,
                        help="Measured K/V cost JSON; requires --kv-mode batched and matching runtime")
    parser.add_argument("--kv-workspace-budget-bytes", type=positive_int, default=None,
                        help="Planner scratch budget per projection; excludes retained backlog and full output buffers")
    parser.add_argument("--kv-plan-max-tokens", type=positive_int, default=128,
                        help="Maximum pending positions covered by the finite planner table")
    parser.add_argument("--kv-cost-objective", choices=["mean", "p90"], default="mean",
                        help="Additive measured per-chunk cost; p90 is not an end-to-end percentile guarantee")


def validate_kv_plan_args(args):
    profile = getattr(args, "kv_plan_profile", None)
    if profile and args.kv_mode != "batched":
        raise ValueError("--kv-plan-profile requires --kv-mode batched")
    if getattr(args, "kv_workspace_budget_bytes", None) is not None and not profile:
        raise ValueError("--kv-workspace-budget-bytes requires --kv-plan-profile")


def bind_kv_planner(model, args):
    """Bind a measured profile once per model, then reuse its precomputed plans."""
    validate_kv_plan_args(args)
    profile = getattr(args, "kv_plan_profile", None)
    if not profile:
        return None
    key = (str(Path(profile).expanduser().resolve()),
           getattr(args, "kv_workspace_budget_bytes", None),
           getattr(args, "kv_plan_max_tokens", 128),
           getattr(args, "kv_chunk_size", 128),
           getattr(args, "kv_cost_objective", "mean"))
    cached = getattr(model, "_frozen_skip_bound_planner", None)
    if cached is not None:
        if cached[0] != key:
            raise ValueError("K/V planner configuration changed for an already bound model")
        return cached[1]
    planner = load_bound_planner(
        key[0], model, budget_bytes=key[1], max_tokens=key[2],
        max_chunk_size=key[3], objective=key[4])
    model._frozen_skip_bound_planner = (key, planner)
    return planner


def kv_execution_config(args, planner=None):
    """Serializable execution settings; the planner hash binds measured contents."""
    profile = getattr(args, "kv_plan_profile", None)
    return {
        "kv_mode": getattr(args, "kv_mode", "eager"),
        "kv_chunk_size": getattr(args, "kv_chunk_size", 128),
        "kv_plan_profile": str(Path(profile).expanduser().resolve()) if profile else None,
        "kv_workspace_budget_bytes": getattr(args, "kv_workspace_budget_bytes", None),
        "kv_plan_max_tokens": getattr(args, "kv_plan_max_tokens", 128),
        "kv_cost_objective": getattr(args, "kv_cost_objective", "mean"),
        "kv_planner": planner.metadata() if planner is not None else None,
    }


def checkpoint_kv_compatibility(checkpoint, args, planner=None):
    """Record execution changes without declaring head weights incompatible.

    Different exact-cache implementations can load the same head, but numerical
    differences can affect routing near thresholds; matching is not validation.
    """
    current = kv_execution_config(args, planner)
    recorded = {key: checkpoint.get("training_" + key) for key in current}
    known = "training_kv_mode" in checkpoint and "training_kv_chunk_size" in checkpoint
    # Profile locations can move without changing their measured contents.
    fields = ("kv_mode", "kv_chunk_size", "kv_planner")
    differences = [key for key in fields if recorded[key] != current[key]] if known else []
    return {
        "status": ("LEGACY_CONFIGURATION_UNKNOWN" if not known else
                   "CHANGED_EXECUTION_CONFIGURATION" if differences else "MATCH"),
        "changed_fields": differences, "training": recorded, "evaluation": current,
        "scope": "execution metadata comparison only; not a numerical equivalence certificate",
    }


def default_device(value):
    if value != "auto":
        return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def default_dtype(value, device):
    if value == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return {"float32": torch.float32, "bfloat16": torch.bfloat16,
            "float16": torch.float16}[value]


def resolve_model_snapshot(model_id, revision):
    """Resolve immutable Qwen assets before asking Transformers to load them.

    Transformers 4.57.3's tokenizer regex check otherwise calls Hub model_info
    even with a cached checkpoint and offline mode. Loading a local snapshot
    avoids that unrelated lookup and keeps tokenizer/model on the same commit.
    """
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Real checkpoint requires --revision with a fixed commit SHA")
    return snapshot_download(
        repo_id=model_id, revision=revision, local_files_only=is_offline_mode(),
        allow_patterns=["*.json", "*.safetensors", "*.model", "merges.txt", "*.jinja"])


def load_model(args):
    device = default_device(args.device)
    dtype = default_dtype(args.dtype, device)
    torch.manual_seed(args.seed)
    tokenizer = None
    if args.model == "synthetic":
        config = Qwen3Config(
            vocab_size=127, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=1024,
            rms_norm_eps=1e-6, attention_dropout=0.0,
            bos_token_id=2, eos_token_id=1, pad_token_id=0,
            layer_types=["full_attention"] * 4)
        config._attn_implementation = "eager"
        model = Qwen3ForCausalLM(config).to(device=device, dtype=dtype)
        input_ids = torch.tensor([[2, 14, 9, 17]], device=device)
        revision = "randomly_initialized_no_checkpoint"
    else:
        snapshot = resolve_model_snapshot(args.model, args.revision)
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, dtype=dtype,
            attn_implementation="eager", trust_remote_code=False)
        model.to(device)
        try:
            input_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": args.prompt}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False,
                return_tensors="pt").to(device)
        except (ValueError, TypeError):
            input_ids = tokenizer(args.prompt, return_tensors="pt")["input_ids"].to(device)
        revision = args.revision
        if model.config.model_type != "qwen3" or len(model.model.layers) != 28:
            raise ValueError("This real-model pilot is limited to Qwen3-0.6B")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    assert getattr(model.config, "_attn_implementation") == "eager"
    assert len(model.model.layers) >= 3
    model._frozen_skip_identity = {"model_id": args.model, "revision": revision,
                                   "seed": args.seed if args.model == "synthetic" else None}
    return model, tokenizer, input_ids, revision, device, dtype


def metadata(model, args, revision, device, dtype):
    planner = bind_kv_planner(model, args)
    return {
        "datetime_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "python": platform.python_version(), "torch": torch.__version__,
        "os": platform.platform(), "cpu_threads": torch.get_num_threads(),
        "cuda_version": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "model_id": args.model, "model_revision": revision,
        "dtype": str(dtype), "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "attention_backend": "eager", "batch": 1,
        "num_layers": len(model.model.layers),
        "hidden_size": model.config.hidden_size,
        "seed": args.seed, "decode_steps": args.decode_steps,
        "tap": args.tap,
        "routing": getattr(args, "routing", "layerwise"),
        "head_architecture": HEAD_ARCHITECTURES[getattr(args, "routing", "layerwise")],
        "kv_mode": getattr(args, "kv_mode", "eager"),
        "lazy_reconstruction": LAZY_RECONSTRUCTIONS[getattr(args, "kv_mode", "eager")],
        **kv_execution_config(args, planner),
        "input_features": INPUT_FEATURES[getattr(args, "routing", "layerwise")],
        "method": "correctness reference: Python mask branching / no compile",
    }


def save_json(path, obj):
    if not path:
        print(json.dumps(obj, indent=2, ensure_ascii=False))
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    print("WROTE", p)


def replay_tokens(model, input_ids, steps):
    # A fixed, valid token sequence independent of experimental branch.
    vocab = model.config.vocab_size
    return [int((input_ids[0, -1].item() + k + 3) % vocab) for k in range(steps)]


def mask_cases(n_middle, n_steps):
    on = [1] * n_middle
    off = [0] * n_middle
    rng = random.Random(731)
    return {
        "all_on": [on.copy() for _ in range(n_steps)],
        "all_off": [off.copy() for _ in range(n_steps)],
        "single_skip": [[0 if i == n_middle // 2 else 1
                         for i in range(n_middle)] for _ in range(n_steps)],
        "alternating": [[(t + i) % 2 for i in range(n_middle)]
                        for t in range(n_steps)],
        "off_then_resume": [off.copy() if t < (n_steps // 2) else on.copy()
                            for t in range(n_steps)],
        "random": [[rng.randrange(2) for _ in range(n_middle)]
                   for _ in range(n_steps)],
    }


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_fixed(model, prompt, tokens, masks=None, mode="eager",
              head_probe=False, tap="post_residual", measure=False,
              routing="layerwise", head=None, deterministic=True, kv_chunk_size=128,
              kv_planner=None):
    """Replay identical tokens with native, forced-mask, or head-selected routing.

    With neither masks nor head this is the native path. A supplied head makes
    decisions from the actual evolving hidden states; forced masks override
    decisions and optionally evaluate the head as a cost/activation probe.
    """
    if masks is not None and len(masks) != len(tokens):
        raise ValueError("One complete mask is required for each replay token")
    cache = DynamicCache(config=model.config)
    router = None
    first_mlp_calls = [0]
    def mlp_hook(module, args, output):
        first_mlp_calls[0] += 1
    mlp_handle = model.model.layers[0].mlp.register_forward_hook(mlp_hook)
    if masks is not None or head is not None:
        if head_probe and head is None:
            head = make_mask_head(model.config.hidden_size,
                                 len(model.model.layers), routing=routing).to(
                device=prompt.device, dtype=torch.float32)
            for p in head.parameters():
                p.requires_grad_(False)
        router = Qwen3ReferenceRouter(model, head=head, mode=mode, tap=tap,
                                     routing=routing, deterministic=deterministic,
                                     kv_chunk_size=kv_chunk_size,
                                     kv_planner=kv_planner if mode == "batched" else None)
    try:
        with torch.no_grad():
            # Prefill all layers once. Do NOT route during prefill.
            _ = model(input_ids=prompt, past_key_values=cache,
                      use_cache=True, logits_to_keep=1)
            sync(prompt.device)
            started = time.perf_counter()
            if router is None:
                outs = []
                for token in tokens:
                    out = model(input_ids=torch.tensor([[token]], device=prompt.device),
                                past_key_values=cache, use_cache=True, logits_to_keep=1)
                    if not measure:
                        outs.append(out.logits[:, -1, :].detach().float().cpu())
                stats = {}
            else:
                outs = []
                with router:
                    for token, mask in zip(tokens, masks if masks is not None
                                           else [None] * len(tokens)):
                        router.begin_decode(mask)
                        out = model(input_ids=torch.tensor([[token]], device=prompt.device),
                                    past_key_values=cache, use_cache=True, logits_to_keep=1)
                        router.end_decode()
                        if not measure:
                            outs.append(out.logits[:, -1, :].detach().float().cpu())
                stats = router.stats_dict()
            sync(prompt.device)
            seconds = time.perf_counter() - started
    finally:
        mlp_handle.remove()
    return (None if measure else torch.stack(outs)), {
        **stats, "first_block_mlp_invocations": first_mlp_calls[0],
        "decode_wall_seconds": seconds if measure else None}


def logit_difference(reference, actual):
    """Report absolute and relative error; only the stated absolute gate passes.

    Near-zero reference logits make elementwise relative error unstable, so its
    denominator floor is recorded and a relative L2 error is included as well.
    These diagnostics never silently replace the predeclared pass criterion.
    """
    reference = reference.double()
    actual = actual.double()
    delta = (reference - actual).abs()
    floor = 1e-6
    return {
        "max_abs_logit_diff": float(delta.max()),
        "max_relative_logit_diff": float((delta / reference.abs().clamp_min(floor)).max()),
        "relative_l2_logit_diff": float(
            torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(reference).clamp_min(floor)),
        "relative_error_denominator_floor": floor,
        "argmax_agreement_fraction": float(
            (reference.argmax(dim=-1) == actual.argmax(dim=-1)).double().mean()),
    }


def verify(model, prompt, revision, device, dtype, args):
    planner = bind_kv_planner(model, args)
    tokens = replay_tokens(model, prompt, args.decode_steps)
    nmid = len(model.model.layers) - 2
    default_tol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 2e-4
    tol = args.tolerance if args.tolerance is not None else default_tol
    check_batched = args.kv_mode == "batched"
    # An explicit batched tolerance must not weaken the retained reference gate.
    reference_tol = default_tol if check_batched else tol
    chunk_size = getattr(args, "kv_chunk_size", 128)
    native, nstats = run_fixed(model, prompt, tokens)
    all_masks = [[1] * nmid for _ in tokens]
    all_on, astats = run_fixed(
        model, prompt, tokens, all_masks, head_probe=True, tap=args.tap,
        routing=args.routing, kv_chunk_size=chunk_size)
    expected_calls = len(tokens) * (nmid if args.routing in LAYERWISE_ROUTING_MODES else 1)
    full_delta = float((native - all_on).abs().max())
    all_on_pass = (full_delta <= reference_tol and astats["first_attention_calls"] == len(tokens)
                   and astats["head_probe_calls"] == expected_calls
                   and astats["tap_reads"] == len(tokens))
    mlp_pass = astats["first_block_mlp_invocations"] == len(tokens) + 1
    rows = []
    batched_rows = []
    planned_rows = []
    for name, masks in mask_cases(nmid, len(tokens)).items():
        eager, es = run_fixed(model, prompt, tokens, masks, mode="eager", tap=args.tap,
                             routing=args.routing, kv_chunk_size=chunk_size)
        lazy, ls = run_fixed(model, prompt, tokens, masks, mode="lazy", tap=args.tap,
                            routing=args.routing, kv_chunk_size=chunk_size)
        differences = logit_difference(eager, lazy)
        # Under exact full-context cache semantics, every deferred position
        # before the last ON must be reconstructed; after it may remain pending.
        missing = sum(len(tokens) -
                      max([i + 1 for i, row in enumerate(masks) if row[j]] or [0])
                      for j in range(nmid))
        actual_pending = ls["pending_positions_at_end"]
        row_pass = differences["max_abs_logit_diff"] <= reference_tol and actual_pending == missing
        rows.append({"case": name, "pass": row_pass,
                     **differences,
                     "eager_skip_projected": es.get("eager_skip_projections", 0),
                     "lazy_reconstructed": ls.get("lazy_reconstructed_positions", 0),
                     "lazy_pending_at_end": actual_pending,
                     "expected_pending": missing})
        if check_batched:
            batched, bs = run_fixed(model, prompt, tokens, masks, mode="batched",
                                    tap=args.tap, routing=args.routing,
                                    kv_chunk_size=chunk_size)
            batch_differences = logit_difference(eager, batched)
            masks_match = es["executed_masks"] == bs["executed_masks"]
            batch_pass = (batch_differences["max_abs_logit_diff"] <= tol
                          and bs["pending_positions_at_end"] == missing and masks_match)
            batched_rows.append({"case": name, "pass": batch_pass,
                                 **batch_differences,
                                 "masks_match": masks_match,
                                 "expected_pending": missing,
                                 "batched_stats": bs})
        if planner is not None:
            planned, ps = run_fixed(
                model, prompt, tokens, masks, mode="batched", tap=args.tap,
                routing=args.routing, kv_chunk_size=chunk_size, kv_planner=planner)
            planned_differences = logit_difference(eager, planned)
            masks_match = es["executed_masks"] == ps["executed_masks"]
            planned_rows.append({
                "case": name,
                "pass": (planned_differences["max_abs_logit_diff"] <= tol
                         and ps["pending_positions_at_end"] == missing and masks_match),
                **planned_differences, "masks_match": masks_match,
                "expected_pending": missing, "batched_stats": ps,
            })
    # Exercise actual feature-conditioned decisions too. These randomly
    # initialized weights test execution semantics, not a learned quality gain.
    head = make_mask_head(model.config.hidden_size, len(model.model.layers),
                          routing=args.routing).to(device=device, dtype=torch.float32)
    pe, pes = run_fixed(model, prompt, tokens, head=head, mode="eager",
                        tap=args.tap, routing=args.routing, kv_chunk_size=chunk_size)
    pl, pls = run_fixed(model, prompt, tokens, head=head, mode="lazy",
                        tap=args.tap, routing=args.routing, kv_chunk_size=chunk_size)
    policy_differences = logit_difference(pe, pl)
    policy_pass = (policy_differences["max_abs_logit_diff"] <= reference_tol
                   and pes["executed_masks"] == pls["executed_masks"]
                   and pes["head_policy_calls"] == expected_calls
                   and pls["head_policy_calls"] == expected_calls)
    batched_policy = None
    if check_batched:
        pb, pbs = run_fixed(model, prompt, tokens, head=head, mode="batched",
                            tap=args.tap, routing=args.routing, kv_chunk_size=chunk_size)
        batch_differences = logit_difference(pe, pb)
        masks_match = pes["executed_masks"] == pbs["executed_masks"]
        batched_policy = {
            "pass": (batch_differences["max_abs_logit_diff"] <= tol and masks_match
                     and pbs["head_policy_calls"] == expected_calls),
            **batch_differences,
            "masks_match": masks_match,
            "head_policy_calls": pbs["head_policy_calls"],
            "expected_head_calls": expected_calls,
            "executed_masks": pbs["executed_masks"],
            "head_status": "randomly_initialized_execution_check_only",
            "batched_stats": pbs,
        }
    batched_pass = (not check_batched or
                    (all(row["pass"] for row in batched_rows) and batched_policy["pass"]))
    planned_policy = None
    if planner is not None:
        pp, pps = run_fixed(
            model, prompt, tokens, head=head, mode="batched", tap=args.tap,
            routing=args.routing, kv_chunk_size=chunk_size, kv_planner=planner)
        planned_differences = logit_difference(pe, pp)
        masks_match = pes["executed_masks"] == pps["executed_masks"]
        planned_policy = {
            "pass": (planned_differences["max_abs_logit_diff"] <= tol and masks_match
                     and pps["head_policy_calls"] == expected_calls),
            **planned_differences, "masks_match": masks_match,
            "head_policy_calls": pps["head_policy_calls"],
            "expected_head_calls": expected_calls,
            "executed_masks": pps["executed_masks"],
            "head_status": "randomly_initialized_execution_check_only",
            "batched_stats": pps,
        }
    planned_pass = (planner is None or
                    (all(row["pass"] for row in planned_rows) and planned_policy["pass"]))
    result = {
        "status": "PASS" if all_on_pass and mlp_pass and policy_pass and batched_pass and planned_pass
                  and all(x["pass"] for x in rows)
                  else "FAIL",
        "environment": metadata(model, args, revision, device, dtype),
        "planned_batched_checked": planner is not None,
        "eager_vs_planned_batched_fixed_replay": planned_rows,
        "feature_selected_eager_vs_planned_batched": planned_policy,
        "native_vs_masked_all_on": {"pass": all_on_pass,
                                    "max_abs_logits": full_delta,
                                    "first_attention_calls": astats.get("first_attention_calls", 0),
                                    "first_mlp_calls": astats["first_block_mlp_invocations"],
                                    "head_probe_calls": astats.get("head_probe_calls", 0)},
        "first_layer_mlp_pass": mlp_pass,
        "eager_vs_lazy_fixed_replay": rows,
        "feature_selected_eager_vs_lazy": {
            "pass": policy_pass, **policy_differences,
            "masks_match": pes["executed_masks"] == pls["executed_masks"],
            "head_policy_calls": pes["head_policy_calls"],
            "expected_head_calls": expected_calls,
            "executed_masks": pes["executed_masks"],
            "head_status": "randomly_initialized_execution_check_only",
        },
        "eager_vs_batched_fixed_replay": batched_rows,
        "feature_selected_eager_vs_batched": batched_policy,
        "batched_checked": check_batched,
        "reference_tolerance": reference_tol,
        "batched_tolerance": tol if check_batched else None,
        "tolerance_explicit_override": args.tolerance is not None,
        "tolerance": tol,
        "claim_scope": "numeric replay correctness only: NOT accuracy or GPU speed",
    }
    save_json(args.output, result)
    if result["status"] != "PASS":
        raise SystemExit(2)


def benchmark(model, prompt, revision, device, dtype, args):
    # This is a REFERENCE Python dispatcher; includes CPU branching overhead.
    planner = bind_kv_planner(model, args)
    tokens = replay_tokens(model, prompt, args.decode_steps)
    nmid = len(model.model.layers) - 2
    cases = mask_cases(nmid, len(tokens))
    result_rows = []
    executions = [
        ("native", None, "eager"),
        ("all_on", cases["all_on"], "eager"),
        ("fixed_skip", cases["single_skip"], "eager"),
        ("dynamic_eager", cases["alternating"], "eager"),
        ("dynamic_lazy", cases["alternating"], "lazy"),
        ("dynamic_batched", cases["alternating"], "batched"),
        ("burst_eager", cases["off_then_resume"], "eager"),
        ("burst_lazy", cases["off_then_resume"], "lazy"),
        ("burst_batched", cases["off_then_resume"], "batched"),
    ]
    if planner is not None:
        executions += [("dynamic_planned_batched", cases["alternating"], "batched"),
                       ("burst_planned_batched", cases["off_then_resume"], "batched")]
    for label, masks, mode in executions:
        selected_planner = planner if "planned_batched" in label else None
        for _ in range(args.warmup):
            run_fixed(model, prompt, tokens, masks, mode=mode, tap=args.tap,
                      head_probe=masks is not None, measure=True, routing=args.routing,
                      kv_chunk_size=args.kv_chunk_size, kv_planner=selected_planner)
        times = []
        for _ in range(args.repeat):
            _, stats = run_fixed(model, prompt, tokens, masks, mode=mode,
                                 tap=args.tap, measure=True, head_probe=masks is not None,
                                 routing=args.routing, kv_chunk_size=args.kv_chunk_size,
                                 kv_planner=selected_planner)
            times.append(stats["decode_wall_seconds"])
        result_rows.append({
            "mode": label, "median_s": statistics.median(times),
            "min_s": min(times), "max_s": max(times),
            "kv_mode": mode, "kv_chunk_size": args.kv_chunk_size,
            "kv_planner": selected_planner.metadata() if selected_planner is not None else None,
            "individual_wall_seconds": times})
    save_json(args.output, {
        "status": "MEASURED_CPU_WALL" if device.type == "cpu" else "MEASURED_GPU_WALL",
        "environment": metadata(model, args, revision, device, dtype),
        "warmup": args.warmup, "repeat": args.repeat,
        "results": result_rows,
        "important": "Python reference, fixed masks and linear head probe, batch 1. Not optimized serving or sampled routing."
    })


def normalize(s):
    return " ".join(str(s).strip().lower().split())


def routed_generate(model, input_ids, head, args, device, eos_token_id=None):
    """Autoregressive frozen-backbone generation with sampled routing actions."""
    cache = DynamicCache(config=model.config)
    controller = Qwen3ReferenceRouter(
        model, head=head, mode=args.kv_mode, tap=args.tap,
        exploration=args.exploration, routing=args.routing,
        kv_chunk_size=getattr(args, "kv_chunk_size", 128),
        kv_planner=bind_kv_planner(model, args))
    eos_ids = getattr(model.generation_config, "eos_token_id", None)
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    if eos_token_id is not None:
        eos_ids.add(eos_token_id)
    if eos_token_id is None:
        # Synthetic structural tests deliberately exercise a fixed horizon.
        eos_ids = set()
    ids = []
    with torch.no_grad():
        initial = model(input_ids=input_ids, past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
        token = int(initial.logits[0, -1].argmax())
        ids.append(token)
        with controller:
            for _ in range(args.max_new_tokens - 1):
                if token in eos_ids:
                    break
                controller.begin_decode()
                output = model(input_ids=torch.tensor([[token]], device=device),
                               past_key_values=cache, use_cache=True, logits_to_keep=1)
                controller.end_decode()
                token = int(output.logits[0, -1].argmax())
                ids.append(token)
    return ids, controller


def rollout(model, tokenizer, prompt, target, head, args, device, task="legacy_exact"):
    # Each rollout executes frozen Qwen3 autoregressively with sampled LAYER
    # decisions, not a teacher-forced search for a fixed layer subset.
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to(device)
    ids, controller = routed_generate(model, input_ids, head, args, device,
                                      eos_token_id=tokenizer.eos_token_id)
    generated = tokenizer.decode(ids, skip_special_tokens=True)
    exact = float(task_exact(generated, target, task))
    # Partial similarity is an auxiliary TRAINING proxy, not task accuracy.
    if task == "gsm8k":
        # Strict exact answer is the primary quality signal. Formatting credit
        # is a separate, bounded training proxy, not benchmark accuracy.
        quality_proxy = 0.9 * exact + 0.1 * float(generated_numeric_answer(generated) is not None)
    else:
        similarity = SequenceMatcher(None, normalize(generated), normalize(target)).ratio()
        quality_proxy = 0.8 * exact + 0.2 * similarity
    mean_active = (sum(sum(int(v) for v in row) for row in controller.masks)
                   / max(1, len(controller.masks) * controller.n_middle))
    reward = quality_proxy - args.cost_weight * mean_active
    if not controller.log_probs:
        return None
    return {"reward": float(reward), "quality_proxy": quality_proxy,
            "exact": exact, "mean_active": mean_active,
            "logp": torch.stack(controller.log_probs).sum(),
            "generated": generated, "mask": controller.masks,
            "decode_steps": len(controller.masks),
            "generated_tokens": len(ids),
            "executed_middle": sum(sum(row) for row in controller.masks),
            "possible_middle": len(controller.masks) * controller.n_middle,
            "kv_stats": {k: controller.stats_dict().get(k, 0) for k in (
                "peak_pending_hidden_bytes", "pending_positions_at_end",
                "lazy_reconstructed_positions", "lazy_materialization_calls",
                "lazy_batched_projection_calls", "largest_projection_batch",
                "shared_pending_reuses")}}


def rloo_loss(group):
    """Full-trajectory score-function loss with leave-one-out baselines."""
    if len(group) < 2:
        raise ValueError("RLOO needs at least two independent routed rollouts")
    rewards = [g["reward"] for g in group]
    return torch.stack([
        -g["logp"] * (g["reward"] -
                      sum(rewards[j] for j in range(len(group)) if j != n) /
                      (len(group) - 1))
        for n, g in enumerate(group)
    ]).mean()


def head_checkpoint(head, model, args, revision, **extra):
    """Versioned head-only payload; old/global weights cannot masquerade as new."""
    return {
        "checkpoint_schema_version": 2,
        "head_architecture": head.architecture, "routing": head.routing,
        "hidden_size": model.config.hidden_size,
        "num_layers": len(model.model.layers), "tap": args.tap,
        "model_id": args.model, "model_revision": revision,
        "head_state_dict": head.state_dict(),
        **{"training_" + key: value for key, value in
           kv_execution_config(args, bind_kv_planner(model, args)).items()},
        "training_lazy_reconstruction": LAZY_RECONSTRUCTIONS[args.kv_mode],
        **extra,
    }


def load_head_checkpoint(checkpoint, model, model_id, revision, tap, routing, device):
    """Load only the explicitly requested architecture and model/tap pairing.

    Pre-migration checkpoints have no architecture tag. They are usable only
    when the caller explicitly selects the early_global historical baseline.
    """
    required = ("head_state_dict", "model_id", "model_revision", "tap", "num_layers")
    for key in required:
        if key not in checkpoint:
            raise ValueError("Invalid head checkpoint: missing " + key)
    if (checkpoint["model_id"] != model_id
            or checkpoint["model_revision"] != revision
            or checkpoint["tap"] != tap
            or checkpoint["num_layers"] != len(model.model.layers)):
        raise ValueError("Head checkpoint/model revision/tap mismatch")
    untagged = not any(k in checkpoint for k in (
        "head_architecture", "routing", "checkpoint_schema_version", "hidden_size"))
    if untagged:
        if routing != "early_global":
            raise ValueError("Legacy untagged checkpoint requires --routing early_global; "
                             "it is not a layerwise checkpoint")
    elif (checkpoint.get("checkpoint_schema_version") != 2
          or checkpoint.get("head_architecture") != HEAD_ARCHITECTURES[routing]
          or checkpoint.get("routing") != routing
          or checkpoint.get("hidden_size") != model.config.hidden_size):
        raise ValueError("Head architecture/routing/hidden-size mismatch")
    head = make_mask_head(model.config.hidden_size, len(model.model.layers),
                          routing=routing).to(device=device, dtype=torch.float32)
    head.load_state_dict(checkpoint["head_state_dict"], strict=True)
    return head


def write_head_checkpoint(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(payload, stream)


def train(model, tokenizer, revision, device, dtype, args):
    bind_kv_planner(model, args)
    if tokenizer is None:
        raise ValueError("Training requires a real checkpoint and tokenizer")
    if not args.dataset:
        raise ValueError("Training requires --dataset train.jsonl")
    if args.rollouts < 2:
        raise ValueError("RLOO needs >=2 independent rollouts per prompt")
    if args.max_new_tokens < 2:
        raise ValueError("Need >=2 generated tokens for decode routing")
    if args.epochs < 1 or not 0.0 < args.initial_on < 1.0:
        raise ValueError("epochs>=1 and 0<initial-on<1 required")
    if Path(args.checkpoint).exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {args.checkpoint}")
    data_bytes = Path(args.dataset).read_bytes()
    examples = jsonl_bytes(data_bytes)
    check_task_rows(examples)
    examples, data_scope = dataset_scope(data_bytes, examples, operation="train",
                                         limit=getattr(args, "limit_examples", None))
    task = data_scope["task"]
    head = make_mask_head(model.config.hidden_size, len(model.model.layers),
                          routing=args.routing).to(
        device=device, dtype=torch.float32)
    initialize_mask_head(head, args.initial_on)
    optim = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
    initial = {k: v.detach().clone() for k, v in head.state_dict().items()}
    training_options = {key: getattr(args, key) for key in (
        "epochs", "rollouts", "max_new_tokens", "lr", "exploration",
        "initial_on", "cost_weight", "allow_cost_only")}
    compact = getattr(args, "compact_records", False)
    total = args.epochs * len(examples)
    identity = {"model": args.model, "revision": revision, "seed": args.seed,
                "architecture": head.architecture, "tap": args.tap,
                "device": str(device), "dtype": str(dtype),
                "torch": str(torch.__version__), "transformers": __import__("transformers").__version__,
                "cpu_threads": torch.get_num_threads(),
                "interop_threads": torch.get_num_interop_threads(),
                "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                "training": training_options, "data": data_scope,
                "compact_records": compact, "source": source_signature(),
                "kv": kv_execution_config(args, bind_kv_planner(model, args))}
    resume = ResumeState(getattr(args, "resume_state", None), identity, device,
                         resume=getattr(args, "resume", False))
    if resume.path and resume.path.resolve() in {Path(args.checkpoint).resolve(),
                                                Path(args.output).resolve() if args.output else None}:
        raise ValueError("Resume state, evaluation checkpoint and report must be distinct")
    records, updates = resume.restore(head, optim, total)
    stop_after = getattr(args, "stop_after_groups", None)
    if stop_after is not None and resume.path is None:
        raise ValueError("--stop-after-groups requires --resume-state")
    start_group = len(records)
    def group_record(epoch, idx, item):
        parameters = tuple(head.parameters())
        available, scores = [], []
        for _ in range(args.rollouts):
            trajectory = rollout(model, tokenizer, item["prompt"], item["answer"],
                                 head, args, device, task=task)
            if trajectory is not None:
                scores.append(capture_score(trajectory, parameters))
                available.append(trajectory)
        row = {"epoch": epoch, "sample": idx, "routed_rollouts": len(available),
               "requested_rollouts": args.rollouts}
        # Preserve every trajectory in the denominator: if any trajectory has
        # no decisions, don't silently condition the RLOO sample on its outcome.
        if len(available) != args.rollouts:
            row["skipped"] = "insufficient routed rollouts"
            return row
        qvals = [g["quality_proxy"] for g in available]
        row.update(mean_quality_proxy=statistics.mean(qvals),
                   mean_exact=statistics.mean(g["exact"] for g in available),
                   mean_active=statistics.mean(g["mean_active"] for g in available))
        if compact:
            row["rollouts"] = [{k: v for k, v in g.items() if k not in ("logp", "mask", "generated")}
                               | {"generated_chars": len(g["generated"]),
                                  "generated_sha256": hashlib.sha256(g["generated"].encode()).hexdigest(),
                                  "decode_steps": len(g["mask"]),
                                  "mask_sha256": hashlib.sha256(json.dumps(g["mask"], separators=(",", ":")).encode()).hexdigest()}
                               for g in available]
        else:
            row["rollouts"] = [{k: v for k, v in g.items() if k != "logp"} for g in available]
        if max(qvals) - min(qvals) < 1e-6 and not any(g["exact"] for g in available) and not args.allow_cost_only:
            row["skipped"] = "no task-quality discrimination"
            return row
        optim.zero_grad(set_to_none=True)
        loss = combine_scores([g["reward"] for g in available], scores, parameters)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).detach().cpu())
        if not math.isfinite(grad_norm):
            raise RuntimeError("Non-finite policy gradient")
        if grad_norm == 0:
            row["skipped"] = "zero gradient"
            return row
        optim.step()
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Frozen model received a gradient")
        row.update(loss=float(loss.detach().cpu()), gradient_norm=grad_norm)
        return row
    for ordinal in range(start_group, total):
        epoch, idx = divmod(ordinal, len(examples))
        row = group_record(epoch, idx, examples[idx])
        records.append(row)
        updates += int("loss" in row)
        stopping = stop_after is not None and len(records) - start_group >= stop_after
        if (len(records) % getattr(args, "checkpoint_every", 32) == 0
                or stopping or len(records) == total):
            resume.save(head, optim, records, updates)
        if stopping and len(records) < total:
            save_json(args.output, {"status": "PAUSED_NOT_EVALUATION_CHECKPOINT",
                                     "completed_groups": len(records), "total_groups": total,
                                     "updates": updates, "data_scope": data_scope})
            return
    changed = any(not torch.equal(v, initial[k]) for k, v in head.state_dict().items())
    result = {"environment": metadata(model, args, revision, device, dtype),
              "status": "TRAINED_NOT_VALIDATED" if updates and changed else "NO_EFFECTIVE_UPDATE",
              "updates": updates, "head_changed": changed, "records": records,
              "training_options": training_options,
              "source_signature": identity["source"],
              "completed_groups": len(records), "total_groups": total,
              "compact_records": compact,
              "trainable_parameters": sum(p.numel() for p in head.parameters()),
              **data_scope,
              "initial_on_before_exploration": args.initial_on,
              "quality_gate_heuristic": not args.allow_cost_only,
              "task": task,
              "reward_definition": ("0.9 * numeric_exact + 0.1 * valid_final_format - cost_weight * active_middle_fraction"
                                    if task == "gsm8k" else
                                    "0.8 * exact + 0.2 * string_similarity - cost_weight * active_middle_fraction"),
              "cost_measure": "executed_middle_fraction_proxy_not_measured_GPU_cost",
              "gradient_method": "trajectory_score_gradients_rloo_v1",
              "no_speed_or_quality_claim": True}
    if not updates or not changed:
        save_json(args.output, result)
        raise SystemExit(3)
    write_head_checkpoint(args.checkpoint, head_checkpoint(
        head, model, args, revision,
        training="on-policy routing RLOO / supplied JSONL task data",
        seed=args.seed, epoch_count=args.epochs, updates=updates,
        training_options=result["training_options"],
        **data_scope, reward_definition=result["reward_definition"],
        source_signature=identity["source"], completed_groups=len(records),
        total_groups=total))
    result["checkpoint"] = str(args.checkpoint)
    result["checkpoint_sha256"] = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    save_json(args.output, result)


def smoke_train(model, prompt, revision, device, dtype, args):
    """Offline plumbing check using an explicitly artificial mask-cost reward.

    This uses a random tiny Qwen3, the real autoregressive routing path and the
    same RLOO loss as train(). It is not a language-quality experiment.
    """
    if args.model != "synthetic":
        raise ValueError("smoke-train is restricted to the random synthetic model")
    planner = bind_kv_planner(model, args)
    if args.rollouts < 2 or args.max_new_tokens < 2:
        raise ValueError("smoke-train needs >=2 rollouts and >=2 generated tokens")
    if Path(args.checkpoint).exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {args.checkpoint}")
    head = make_mask_head(model.config.hidden_size, len(model.model.layers),
                          routing=args.routing).to(device=device, dtype=torch.float32)
    initialize_mask_head(head, 0.5)
    original_head = {k: v.detach().clone() for k, v in head.state_dict().items()}
    original_model = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optim = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
    records = []
    for update in range(2):
        group = []
        for _ in range(args.rollouts):
            ids, controller = routed_generate(model, prompt, head, args, device)
            if not controller.log_probs:
                raise RuntimeError("Synthetic generation produced no routed decisions")
            active = sum(sum(row) for row in controller.masks)
            total = len(controller.masks) * controller.n_middle
            group.append({"reward": -active / total,
                          "logp": torch.stack(controller.log_probs).sum(),
                          "mask": controller.masks, "generated_ids": ids})
        loss = rloo_loss(group)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        gradients = [p.grad for p in head.parameters()]
        if any(g is None or not torch.isfinite(g).all() for g in gradients):
            raise RuntimeError("Synthetic RLOO did not produce finite gradients for every head")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
        if not math.isfinite(grad_norm) or grad_norm == 0:
            raise RuntimeError("Synthetic RLOO update has no effective finite gradient")
        optim.step()
        records.append({"update": update + 1, "loss": float(loss.detach()),
                        "gradient_norm": grad_norm,
                        "rollouts": [{k: v for k, v in g.items() if k != "logp"}
                                     for g in group]})
    changed = any(not torch.equal(v, original_head[k]) for k, v in head.state_dict().items())
    backbone_unchanged = (all(torch.equal(v, original_model[k])
                              for k, v in model.state_dict().items())
                          and all(p.grad is None and not p.requires_grad
                                  for p in model.parameters()))
    if args.routing in LAYERWISE_ROUTING_MODES:
        per_head_changed = [any(not torch.equal(v, original_head[f"heads.{i}.{k}"])
                                for k, v in layer.state_dict().items())
                            for i, layer in enumerate(head.heads)]
    else:
        per_head_changed = [changed]
    if not (changed and backbone_unchanged and all(per_head_changed)):
        raise RuntimeError("Synthetic update/frozen-backbone invariant failed")
    payload = head_checkpoint(
        head, model, args, revision, training="synthetic_mask_cost_only_structural_smoke",
        updates=len(records), seed=args.seed)
    write_head_checkpoint(args.checkpoint, payload)
    restored = load_head_checkpoint(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True),
        model, args.model, revision, args.tap, args.routing, device)
    tokens = replay_tokens(model, prompt, args.decode_steps)
    before, bs = run_fixed(model, prompt, tokens, head=head, tap=args.tap,
                           mode=args.kv_mode, routing=args.routing,
                           kv_chunk_size=getattr(args, "kv_chunk_size", 128),
                           kv_planner=planner)
    after, afs = run_fixed(model, prompt, tokens, head=restored, tap=args.tap,
                           mode=args.kv_mode, routing=args.routing,
                           kv_chunk_size=getattr(args, "kv_chunk_size", 128),
                           kv_planner=planner)
    difference = float((before - after).abs().max())
    if difference != 0 or bs["executed_masks"] != afs["executed_masks"]:
        raise RuntimeError("Head checkpoint roundtrip changed routed execution")
    result = {
        "status": "PASS_STRUCTURAL_TRAINING_ONLY",
        "environment": metadata(model, args, revision, device, dtype),
        "updates": len(records), "head_changed": changed,
        "per_head_changed": per_head_changed,
        "frozen_backbone_unchanged": backbone_unchanged,
        "checkpoint_roundtrip_max_abs_logits": difference,
        "checkpoint_roundtrip_masks_match": True,
        "checkpoint": str(args.checkpoint),
        "trainable_parameters": sum(p.numel() for p in head.parameters()),
        "reward_definition": "negative active-layer fraction; artificial wiring check only",
        "records": records,
        "claim_scope": "Random tiny Qwen3; verifies optimizer/gradients/checkpoint execution, not quality or speed",
    }
    save_json(args.output, result)
    return result


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["verify", "bench", "train", "smoke-train"])
    p.add_argument("--model", default="synthetic",
                   help="synthetic or Qwen/Qwen3-0.6B")
    p.add_argument("--revision", help="REQUIRED immutable commit SHA for real model")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", default="auto",
                   choices=["auto", "float32", "bfloat16", "float16"])
    p.add_argument("--tap", default="post_residual",
                   choices=["pre_residual", "post_residual"])
    p.add_argument("--routing", choices=ROUTING_MODES, default="layerwise",
                   help="layerwise: first tap + current layer input; early_global: historical baseline")
    p.add_argument("--kv-mode", choices=KV_MODES, default="eager",
                   help="eager, per-position lazy reference, or pooled batched KV; verify always checks reference")
    p.add_argument("--kv-chunk-size", type=positive_int, default=128,
                   help="Maximum pending positions per batched projection; does not bound retained backlog")
    add_kv_plan_arguments(p)
    p.add_argument("--prompt", default="Reply with one integer only. What is 3 + 4?")
    p.add_argument("--decode-steps", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--output", default=None)
    p.add_argument("--tolerance", type=nonnegative_finite_float, default=None,
                   help="Explicit absolute logit gate; batched runs retain the dtype-default reference gate")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--dataset", default=None)
    p.add_argument("--limit-examples", type=positive_int, default=None,
                   help="Diagnostic prefix; full and used data hashes are recorded")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--rollouts", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--exploration", type=float, default=0.05)
    p.add_argument("--initial-on", type=float, default=0.95,
                   help="Initial per-layer Bernoulli p, before exploration (pilot default)")
    p.add_argument("--cost-weight", type=float, default=0.02)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--allow-cost-only", action="store_true")
    p.add_argument("--checkpoint", default="checkpoints/router_pilot.pt")
    p.add_argument("--resume-state", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint-every", type=positive_int, default=32)
    p.add_argument("--stop-after-groups", type=positive_int, default=None)
    p.add_argument("--compact-records", action="store_true")
    return p


def main():
    p = make_parser()
    args = p.parse_args()
    if args.decode_steps < 2 or args.repeat < 1:
        p.error("decode-steps must be >=2, repeat must be >=1")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    try:
        validate_kv_plan_args(args)
    except ValueError as error:
        p.error(str(error))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tok, prompt, rev, device, dtype = load_model(args)
    bind_kv_planner(model, args)
    if args.command == "verify":
        verify(model, prompt, rev, device, dtype, args)
    elif args.command == "bench":
        benchmark(model, prompt, rev, device, dtype, args)
    elif args.command == "smoke-train":
        smoke_train(model, prompt, rev, device, dtype, args)
    else:
        train(model, tok, rev, device, dtype, args)


if __name__ == "__main__":
    main()
