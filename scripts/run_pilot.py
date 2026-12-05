#!/usr/bin/env python3
"""One-command, gated experiment runner. Run from an installed checkout.

Default smoke stage requires no pretrained model download and uses CPU.
Real and pilot stages require explicit device, immutable model revision,
and a new output directory. No cloud job is created by this script.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-0.6B"
# Public HF model commit observed via model_info on 2026-11-25.
DEFAULT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["smoke", "real", "pilot"], default="smoke")
    p.add_argument("--device", choices=["cpu", "cuda"], default=None)
    p.add_argument("--revision", default=DEFAULT_REVISION)
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default=None)
    p.add_argument("--tap", choices=["pre_residual", "post_residual"], default="post_residual")
    p.add_argument("--routing", choices=["layerwise", "layerwise_current_only", "layerwise_shared_only", "layerwise_constant", "early_global"], default="layerwise")
    p.add_argument("--kv-mode", choices=["eager", "lazy", "batched"], default="eager")
    p.add_argument("--kv-chunk-size", type=positive_int, default=128,
                   help="Maximum pending positions per batched projection, not retained backlog")
    p.add_argument("--kv-plan-profile", default=None,
                   help="Measured K/V cost JSON for batched mode; runtime must match calibration")
    p.add_argument("--kv-workspace-budget-bytes", type=positive_int, default=None,
                   help="Per-projection planner scratch budget, not total retained memory")
    p.add_argument("--kv-plan-max-tokens", type=positive_int, default=128,
                   help="Maximum pending positions covered by the finite planner table")
    p.add_argument("--kv-cost-objective", choices=["mean", "p90"], default="mean",
                   help="Additive per-chunk measured cost, not an end-to-end percentile")
    p.add_argument("--tolerance", type=nonnegative_finite_float, default=None,
                   help="Explicit verification gate; batched runs keep the strict reference gate")
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--decode-steps", type=int, default=6)
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--train-dataset", default="data/pilot/train_multistep.jsonl")
    p.add_argument("--dev-dataset", default="data/pilot/dev_multistep.jsonl")
    p.add_argument("--train-limit", type=positive_int, default=None)
    p.add_argument("--dev-limit", type=positive_int, default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--rollouts", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--initial-on", type=float, default=0.85)
    p.add_argument("--exploration", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cost-weight", type=float, default=0.02)
    args = p.parse_args()
    if args.kv_plan_profile and args.kv_mode != "batched":
        p.error("--kv-plan-profile requires --kv-mode batched")
    if args.kv_workspace_budget_bytes is not None and not args.kv_plan_profile:
        p.error("--kv-workspace-budget-bytes requires --kv-plan-profile")
    if args.kv_plan_profile:
        args.kv_plan_profile = str(Path(args.kv_plan_profile).expanduser().resolve())
    if args.stage != "smoke" and args.device is None:
        p.error("real/pilot stages require explicit --device cpu or --device cuda")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        p.error("revision must be a full 40-character commit SHA")
    if args.decode_steps < 2 or args.threads < 1:
        p.error("decode-steps>=2 and threads>=1 required")
    if args.epochs < 1 or args.rollouts < 2 or args.max_new_tokens < 2:
        p.error("epochs>=1, rollouts>=2 and max-new-tokens>=2 required")
    if not 0 < args.initial_on < 1 or not 0 <= args.exploration < 0.5 or args.lr <= 0:
        p.error("Require 0<initial-on<1, 0<=exploration<0.5 and lr>0")
    device = args.device or "cpu"
    if args.stage == "smoke" and device != "cpu":
        p.error("smoke stage is CPU only")
    dtype = args.dtype or ("bfloat16" if device == "cuda" else "float32")
    if args.stage == "smoke" and dtype != "float32":
        p.error("smoke stage uses FP32")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (args.run_dir or (ROOT / "runs" / f"{args.stage}_{stamp}")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
               MKL_NUM_THREADS=str(args.threads), TOKENIZERS_PARALLELISM="false")
    if args.stage == "smoke":
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                             cwd=ROOT, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        sha, dirty = None, None
    manifest = {"status": "RUNNING", "stage": args.stage, "source_commit": sha,
                "tracked_worktree_dirty": dirty, "device": device, "dtype": dtype,
                "tap": args.tap, "seed": args.seed, "routing": args.routing,
                "kv_mode": args.kv_mode, "kv_chunk_size": args.kv_chunk_size,
                "kv_plan_profile": args.kv_plan_profile,
                "kv_workspace_budget_bytes": args.kv_workspace_budget_bytes,
                "kv_plan_max_tokens": args.kv_plan_max_tokens,
                "kv_cost_objective": args.kv_cost_objective,
                "tolerance_explicit_override": args.tolerance,
                "threads": args.threads,
                "model_revision": args.revision if args.stage != "smoke" else None,
                "started_utc": stamp, "commands": [],
                "training_options": {
                    key: getattr(args, key) for key in (
                        "train_dataset", "dev_dataset", "train_limit", "dev_limit", "epochs", "rollouts",
                        "max_new_tokens", "initial_on", "exploration", "lr", "cost_weight")},
                "source_file_sha256": {
                    str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for directory in ("src", "experiments", "scripts", "tests")
                    for path in sorted((ROOT / directory).rglob("*.py"))}}

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def step(name, command):
        row = {"name": name, "command": command, "status": "RUNNING"}
        manifest["commands"].append(row)
        save()
        print(f"=== {name} ===", flush=True)
        with (out / f"{name}.log").open("w") as f:
            proc = subprocess.run(command, cwd=ROOT, env=env,
                                  stdout=f, stderr=subprocess.STDOUT, text=True)
        row["returncode"] = proc.returncode
        row["status"] = "PASS" if proc.returncode == 0 else "FAIL"
        save()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)

    common = ["--device", device, "--dtype", dtype, "--seed", str(args.seed),
              "--decode-steps", str(args.decode_steps), "--routing", args.routing,
              "--kv-chunk-size", str(args.kv_chunk_size)]
    plan_options = []
    if args.kv_plan_profile:
        plan_options = ["--kv-plan-profile", args.kv_plan_profile,
                        "--kv-plan-max-tokens", str(args.kv_plan_max_tokens),
                        "--kv-cost-objective", args.kv_cost_objective]
        if args.kv_workspace_budget_bytes is not None:
            plan_options += ["--kv-workspace-budget-bytes", str(args.kv_workspace_budget_bytes)]
    verification_options = ["--kv-mode", args.kv_mode] + plan_options
    if args.tolerance is not None:
        verification_options += ["--tolerance", str(args.tolerance)]
    cli = [sys.executable, "experiments/qwen3/run.py"]
    try:
        if args.stage == "smoke":
            step("pytest", [sys.executable, "-m", "pytest", "-q", "tests"])
            for tap in ("pre_residual", "post_residual"):
                name = "verify_" + tap
                step(name, cli + ["verify", "--model", "synthetic", "--tap", tap]
                     + common + verification_options
                     + ["--output", str(out / (name + ".json"))])
            for kv_mode in ("eager", "lazy", "batched"):
                name = "smoke_train_" + kv_mode
                step(name, cli + ["smoke-train", "--model", "synthetic",
                     "--tap", args.tap, "--kv-mode", kv_mode,
                     "--max-new-tokens", str(args.decode_steps + 1),
                     "--checkpoint", str(out / (name + ".pt")),
                     "--output", str(out / (name + ".json"))] + common
                     + (plan_options if kv_mode == "batched" else []))
            step("bench_smoke", cli + ["bench", "--model", "synthetic", "--tap", args.tap,
                 "--warmup", "1", "--repeat", "2", "--kv-mode", args.kv_mode] + common + plan_options
                 + ["--output", str(out / "bench_smoke.json")])
        else:
            model_args = ["--model", MODEL, "--revision", args.revision, "--tap", args.tap]
            step("verify_real", cli + ["verify"] + model_args + common + verification_options
                 + ["--output", str(out / "verify_real.json")])
            if args.stage == "pilot":
                ckpt = str(out / "router.pt")
                # All training occurs only after the same model, tap and dtype
                # have passed numerical verification.
                step("train", cli + ["train"] + model_args + common + plan_options
                     + ["--dataset", args.train_dataset, "--kv-mode", args.kv_mode,
                        "--epochs", str(args.epochs), "--rollouts", str(args.rollouts),
                        "--max-new-tokens", str(args.max_new_tokens),
                        "--initial-on", str(args.initial_on), "--exploration", str(args.exploration),
                        "--lr", str(args.lr), "--cost-weight", str(args.cost_weight),
                        "--checkpoint", ckpt, "--output", str(out / "train.json")]
                     + (["--limit-examples", str(args.train_limit)] if args.train_limit else []))
                step("dev", [sys.executable, "experiments/qwen3/evaluate.py"]
                     + model_args + ["--device", device, "--dtype", dtype,
                        "--seed", str(args.seed), "--checkpoint", ckpt,
                        "--dataset", args.dev_dataset, "--kv-mode", args.kv_mode,
                        "--kv-chunk-size", str(args.kv_chunk_size),
                        "--routing", args.routing, "--max-new-tokens", str(args.max_new_tokens),
                        "--output", str(out / "dev.json")] + plan_options
                     + (["--limit-examples", str(args.dev_limit)] if args.dev_limit else []))
                step("bench", cli + ["bench"] + model_args + common + plan_options
                     + ["--warmup", "2", "--repeat", "5", "--kv-mode", args.kv_mode,
                        "--output", str(out / "bench.json")])
        manifest["status"] = "COMPLETED_NOT_SCIENTIFIC_VALIDATION"
        save()
    except (subprocess.CalledProcessError, OSError) as e:
        manifest["status"] = "STOPPED"
        manifest["error"] = str(e)
        save()
        print("STOPPED. Inspect", out, file=sys.stderr)
        return e.returncode if isinstance(e, subprocess.CalledProcessError) else 1
    print("COMPLETE", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
