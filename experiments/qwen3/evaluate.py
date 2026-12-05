"""Held-out smoke evaluation of a trained Qwen3 linear layer-mask head.

Runs native full model, simple fixed masks, and deterministic learned head
on identical *prompts*. They generate their own outputs, unlike fixed-token
KV correctness replay. The supplied debug dev set is NOT a scientific test.
"""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from frozen_skip.qwen3_reference import Qwen3ReferenceRouter
from frozen_skip.task_data import jsonl_bytes, check_task_rows, task_exact, dataset_scope
if __package__:
    from .run import (KV_MODES, ROUTING_MODES, add_kv_plan_arguments, bind_kv_planner,
                      checkpoint_kv_compatibility, load_head_checkpoint, load_model,
                      metadata, normalize, positive_int, save_json, validate_kv_plan_args)
else:
    from run import (KV_MODES, ROUTING_MODES, add_kv_plan_arguments, bind_kv_planner,
                     checkpoint_kv_compatibility, load_head_checkpoint, load_model,
                     metadata, normalize, positive_int, save_json, validate_kv_plan_args)


def generate(model, tokenizer, prompt, mode, head, max_tokens, tap, device,
             routing="layerwise", kv_mode="eager", kv_chunk_size=128, kv_planner=None):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt").to(device)
    cache = DynamicCache(config=model.config)
    controller = None
    nmid = len(model.model.layers) - 2
    if mode != "native":
        controller = Qwen3ReferenceRouter(model, head=head if mode == "learned" else None,
                                           mode=kv_mode, tap=tap, exploration=0.0,
                                           routing=routing, deterministic=True,
                                           kv_chunk_size=kv_chunk_size,
                                           kv_planner=kv_planner if kv_mode == "batched" else None)
    generated = []
    with torch.no_grad():
        prefill = model(input_ids=ids, past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
        tok = int(prefill.logits[0, -1].argmax())
        generated.append(tok)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        if controller is not None:
            controller.__enter__()
        try:
            for _ in range(max_tokens - 1):
                if tok == tokenizer.eos_token_id:
                    break
                if controller is not None:
                    if mode == "learned":
                        controller.begin_decode()  # feature-selected mask
                    elif mode == "every_other":
                        controller.begin_decode([int(i % 2 == 0) for i in range(nmid)])
                    elif mode == "every_fourth":
                        controller.begin_decode([int(i % 4 == 0) for i in range(nmid)])
                    else:
                        raise ValueError(mode)
                out = model(input_ids=torch.tensor([[tok]], device=device),
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
                if controller is not None:
                    controller.end_decode()
                tok = int(out.logits[0, -1].argmax())
                generated.append(tok)
        finally:
            if controller is not None:
                controller.__exit__(None, None, None)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    masks = controller.masks if controller is not None else None
    active_rate = (sum(sum(x) for x in masks) / (len(masks) * nmid)
                   if masks else 1.0)
    return tokenizer.decode(generated, skip_special_tokens=True), elapsed, active_rate


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--revision", required=True, help="Immutable checkpoint SHA")
    p.add_argument("--checkpoint", required=True, help="Head-only pilot checkpoint")
    p.add_argument("--dataset", default="data/pilot/dev_arithmetic.jsonl")
    p.add_argument("--limit-examples", type=positive_int, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    p.add_argument("--tap", default="post_residual",
                   choices=["pre_residual", "post_residual"])
    p.add_argument("--routing", choices=ROUTING_MODES, default="layerwise")
    p.add_argument("--kv-mode", choices=KV_MODES, default="eager")
    p.add_argument("--kv-chunk-size", type=positive_int, default=128,
                   help="Maximum pending positions per batched projection, not retained backlog")
    add_kv_plan_arguments(p)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--output", default=None)
    return p


def main():
    p = make_parser()
    args = p.parse_args()
    if args.revision in {"main", "master"} or len(args.revision) < 10:
        p.error("Real pretrained checkpoint needs an immutable commit SHA")
    if args.max_new_tokens < 2:
        p.error("max-new-tokens must be >=2 to evaluate routed decode")
    try:
        validate_kv_plan_args(args)
    except ValueError as error:
        p.error(str(error))
    # load_model needs these two run-specific fields even in evaluation.
    args.prompt = "Return only the integer answer."
    args.decode_steps = args.max_new_tokens
    model, tokenizer, _, revision, device, dtype = load_model(args)
    if tokenizer is None:
        p.error("Evaluation requires a pretrained checkpoint")
    planner = bind_kv_planner(model, args)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    head = load_head_checkpoint(checkpoint, model, args.model, revision,
                                args.tap, args.routing, device)
    head.eval()
    for q in head.parameters():
        q.requires_grad_(False)
    data_bytes = Path(args.dataset).read_bytes()
    examples = jsonl_bytes(data_bytes)
    check_task_rows(examples)
    examples, data_scope = dataset_scope(data_bytes, examples, operation="evaluate",
                                         limit=args.limit_examples)
    task = data_scope["task"]
    if checkpoint.get("dataset_sha256") == data_scope["dataset_sha256"]:
        raise ValueError("Training and evaluation data are identical")
    if task == "gsm8k" and checkpoint.get("dataset_split") != "train":
        raise ValueError("GSM8K checkpoint must originate from the registered train split")
    if checkpoint.get("task", "legacy_exact") != task:
        raise ValueError("Checkpoint/task mismatch")
    rows = []
    modes = ["native", "every_other", "every_fourth", "learned"]
    for item in examples:
        output = {"prompt": item["prompt"], "expected": item["answer"], "modes": {}}
        for mode in modes:
            text, seconds, rate = generate(
                model, tokenizer, item["prompt"], mode, head, args.max_new_tokens,
                args.tap, device, routing=args.routing, kv_mode=args.kv_mode,
                kv_chunk_size=args.kv_chunk_size,
                kv_planner=planner if mode != "native" else None)
            output["modes"][mode] = {
                "generated": text, "exact": int(task_exact(text, item["answer"], task)),
                "decode_wall_s": seconds, "mean_active_middle": rate}
        rows.append(output)
    summaries = {}
    for mode in modes:
        summaries[mode] = {
            "exact_accuracy": sum(x["modes"][mode]["exact"] for x in rows) / len(rows),
            "median_decode_wall_s": statistics.median(x["modes"][mode]["decode_wall_s"]
                                                      for x in rows),
            "mean_active_middle": statistics.mean(x["modes"][mode]["mean_active_middle"]
                                                  for x in rows)}
    result = {
        "status": "DEV_SMOKE_NOT_SCIENTIFIC_BENCHMARK",
        "environment": metadata(model, args, revision, device, dtype),
        "model": args.model, "revision": revision, "tap": args.tap,
        "routing": args.routing, "head_architecture": head.architecture,
        "kv_mode": args.kv_mode,
        "kv_chunk_size": args.kv_chunk_size,
        "checkpoint_execution_compatibility": checkpoint_kv_compatibility(
            checkpoint, args, planner),
        **data_scope,
        "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "device": str(device), "dtype": str(dtype), "examples": len(rows),
        "modes": summaries, "per_example": rows,
        "limitations": [
            "Supplied JSONL dev set; this runner does not establish benchmark validity",
            "every_other/every_fourth are not the best fixed masks",
            "Python reference dispatcher; batch=1; cache mode recorded explicitly",
            "Decode wall time includes CPU synchronization and varies by answer length; not a speed comparison",
            "No statistical power or quality noninferiority conclusion"]
    }
    save_json(args.output, result)


if __name__ == "__main__":
    main()
