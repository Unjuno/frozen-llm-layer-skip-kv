"""Pre-registered DEV selection and held-out PILOT evaluation.

The primary task is free-generation GSM8K numeric exact accuracy. Selection
uses only DEV, with a finite candidate set and a declared compute-proxy band.
PILOT is diagnostic, never the official TEST. All time measurements use
separate fixed-length token replays; variable answer length is not a speedup.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
import torch
from transformers import DynamicCache

from frozen_skip.task_data import GSM8K_SPLITS, jsonl_bytes, check_task_rows, dataset_scope, task_exact, generated_numeric_answer, numeric_answer
from frozen_skip.training_state import source_signature, digest
from frozen_skip.qwen3_reference import LAYERWISE_ROUTING_MODES, Qwen3ReferenceRouter
from experiments.qwen3.run import (
    load_model, load_head_checkpoint, run_fixed, replay_tokens, sync, metadata,
    checkpoint_kv_compatibility, bind_kv_planner, add_kv_plan_arguments,
)

THRESHOLDS = (.3, .5, .65, .8, .9, .95)
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
PRIMARY_SEEDS = (20261206, 20261207, 20261208)
EVAL_SEED = 20261209


def save_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def study_source():
    here = Path(__file__).resolve()
    return {**source_signature(), "experiments/qwen3/study.py": digest(here)}


def encode(tokenizer, prompt, device):
    return tokenizer.apply_chat_template(
        [{"role":"user", "content":prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to(device)


def fixed_candidates(n, target):
    # Predeclare spaced/early/late masks at the closest three discrete budgets.
    middle = round(n * target)
    out = {}
    seen = set()
    for k in sorted({max(1, min(n-1, middle+j)) for j in (-1,0,1)}):
        for shape, kept in (
            ("spaced", {i*n//k for i in range(k)}),
            ("early", set(range(k))),
            ("late", set(range(n-k,n))),
        ):
            mask = tuple(int(i in kept) for i in range(n))
            if mask not in seen:
                out[f"{shape}_{k}"] = list(mask)
                seen.add(mask)
    return out


def score(rows):
    if not rows:
        raise ValueError("No evaluation rows")
    steps = sum(x["decode_steps"] for x in rows)
    possible = sum(x["possible_middle"] for x in rows)
    # No routed decode means no evidence of a cheaper path.
    return {"n": len(rows),
            "accuracy": sum(x["exact"] for x in rows)/len(rows),
            "format_rate": sum(x["valid_format"] for x in rows)/len(rows),
            "active_fraction": sum(x["executed_middle"] for x in rows)/possible if possible else None,
            "decode_steps": steps,
            "zero_decode_examples": sum(x["decode_steps"] == 0 for x in rows),
            "capped_examples": sum(x["capped"] for x in rows)}



def candidate_names(routing, nmid, target):
    if routing == "layerwise_constant":
        # Constant inputs cannot produce a token-dependent decision. Rank
        # the learned per-layer biases and evaluate exact fixed cardinalities
        # instead of letting a coarse scalar threshold make this control
        # spuriously infeasible. Ties are resolved by layer index.
        mid = round(nmid * target)
        return [f"topk_{k}" for k in sorted({max(1,min(nmid-1,mid+j)) for j in (-1,0,1)})]
    return [str(t) for t in THRESHOLDS]


def candidate_head(checkpoint, model, args, revision, device, name):
    if name not in candidate_names(args.routing,len(model.model.layers)-2,args.target_active):
        raise ValueError("Unknown registered routing candidate")
    if args.routing != "layerwise_constant":
        return shifted_head(checkpoint,model,args,revision,device,float(name))
    head=load_head_checkpoint(checkpoint,model,args.model,revision,args.tap,args.routing,device)
    k=int(name.split("_")[1])
    with torch.no_grad():
        biases=[float(layer.bias.item()) for layer in head.heads]
        if not all(math.isfinite(b) for b in biases): raise ValueError("Non-finite constant bias")
        keep=set(sorted(range(len(biases)),key=lambda i:(-biases[i],i))[:k])
        for i,layer in enumerate(head.heads): layer.bias.fill_(1.0 if i in keep else -1.0)
    head.eval()
    return head

def choose(dev, *, target, band, match_active=None):
    """Select strongest accuracy inside a prespecified common proxy band."""
    lo, hi = target-band, target+band
    feasible = [(name, stats) for name,stats in dev.items()
                if stats["active_fraction"] is not None and lo <= stats["active_fraction"] <= hi
                and (match_active is None or abs(stats["active_fraction"]-match_active)<=band)]
    if not feasible:
        return None
    return min(feasible, key=lambda z: (-z[1]["accuracy"], abs(z[1]["active_fraction"]-target),
                                       z[1]["active_fraction"], z[0]))[0]


def shifted_head(checkpoint, model, args, revision, device, threshold):
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be in (0,1)")
    head = load_head_checkpoint(checkpoint, model, args.model, revision, args.tap, args.routing, device)
    with torch.no_grad():
        shift = math.log(threshold/(1-threshold))
        for layer in head.heads:
            layer.bias.sub_(shift)
    head.eval()
    return head


@torch.no_grad()
def generate_row(model, tokenizer, row, args, device, planner, *, head=None, mask=None):
    if head is not None and mask is not None:
        raise ValueError("Exactly one routing method")
    prompt = encode(tokenizer, row["prompt"], device)
    cache = DynamicCache(config=model.config)
    nmid = len(model.model.layers)-2
    router = (None if head is None and mask is None else Qwen3ReferenceRouter(
        model, head=head, mode=args.kv_mode, tap=args.tap, exploration=0.0,
        deterministic=True, routing=args.routing, kv_chunk_size=args.kv_chunk_size,
        kv_planner=planner if args.kv_mode == "batched" else None))
    first = model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
    token = int(first.logits[0,-1].argmax())
    ids = [token]
    # Qwen tokenizer may expose multiple EOS IDs in generation_config.
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    eos.add(tokenizer.eos_token_id)
    sync(device)
    start = time.perf_counter()
    if router is not None:
        router.__enter__()
    try:
        for _ in range(args.max_new_tokens-1):
            if token in eos:
                break
            if router is not None:
                router.begin_decode(mask)
            out = model(input_ids=torch.tensor([[token]],device=device), past_key_values=cache,
                        use_cache=True,logits_to_keep=1)
            if router is not None:
                router.end_decode()
            token = int(out.logits[0,-1].argmax())
            ids.append(token)
    finally:
        if router is not None:
            router.__exit__(None,None,None)
    sync(device)
    wall = time.perf_counter()-start
    steps = len(ids)-1
    masks = router.masks if router is not None else None
    text = tokenizer.decode(ids,skip_special_tokens=True)
    actual = sum(sum(m) for m in masks) if masks is not None else steps*nmid
    if masks is not None and len(masks)!=steps:
        raise RuntimeError("Missing router decision")
    return {"id":row["id"], "exact":int(task_exact(text,row["answer"],"gsm8k")),
            "valid_format":int(generated_numeric_answer(text) is not None),
            "strict_hash_format":int(numeric_answer(text) is not None), "generated":text,
            "token_ids":ids, "mask_trace":masks, "decode_steps":steps,
            "executed_middle":actual,"possible_middle":steps*nmid,
            "capped":int(len(ids)==args.max_new_tokens and token not in eos),
            "variable_length_decode_s_diagnostic":wall}


def paired_accuracy(a,b,*,seed=EVAL_SEED, draws=4000):
    if len(a)!=len(b) or not a or [x["id"] for x in a]!=[x["id"] for x in b]:
        raise ValueError("Paired evaluation identity mismatch")
    d=[x["exact"]-y["exact"] for x,y in zip(a,b)]
    rng=random.Random(seed)
    sims=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(draws))
    return {"difference":statistics.mean(d), "ci95_percentile":[sims[int(.025*draws)],sims[min(draws-1,int(.975*draws))]],
            "n_prompt_pairs":len(d),"bootstrap_draws":draws,
            "scope":"paired prompt bootstrap, conditional on this trained head; not seed uncertainty"}


def read_split(path, role, limit):
    raw=Path(path).read_bytes(); rows=jsonl_bytes(raw); check_task_rows(rows)
    used,info=dataset_scope(raw,rows,operation="evaluate",limit=limit)
    if info["dataset_split"]!=role:
        raise ValueError(f"Required {role} split")
    return used,info


def config(args):
    return {k:getattr(args,k) for k in ("model","revision","device","dtype","tap","routing","kv_mode",
                "kv_chunk_size","max_new_tokens","seed","kv_plan_profile","kv_workspace_budget_bytes",
                "kv_plan_max_tokens","kv_cost_objective")}


def validate_checkpoint(args,checkpoint,model,revision,device,planner):
    if args.routing not in LAYERWISE_ROUTING_MODES:
        raise ValueError("Use a predeclared layerwise ablation")
    if checkpoint.get("dataset_split")!="train" or checkpoint.get("task")!="gsm8k":
        raise ValueError("Requires registered GSM8K train checkpoint")
    if (checkpoint.get("completed_groups")!=checkpoint.get("total_groups") or
        not isinstance(checkpoint.get("updates"),int) or checkpoint["updates"]<=0):
        raise ValueError("Requires complete effective training")
    if checkpoint.get("source_signature")!=source_signature():
        raise ValueError("Training source mismatch")
    if checkpoint_kv_compatibility(checkpoint,args,planner)["status"]!="MATCH":
        raise ValueError("Training/evaluation KV execution mismatch")
    if checkpoint.get("training_options",{}).get("max_new_tokens")!=args.max_new_tokens:
        raise ValueError("Training/evaluation generation cap mismatch")
    if checkpoint.get("seed") not in PRIMARY_SEEDS:
        raise ValueError("Not a registered training seed")
    load_head_checkpoint(checkpoint,model,args.model,revision,args.tap,args.routing,device)


def select(model,tokenizer,args,revision,device,planner,ckpt):
    rows,scope=read_split(args.dataset,"dev",args.limit_examples)
    native=[generate_row(model,tokenizer,r,args,device,planner) for r in rows]
    native_stats=score(native)
    results={"native":native}
    fixed=fixed_candidates(len(model.model.layers)-2,args.target_active)
    # A weak native model does not establish a useful training signal.
    reason=None
    if native_stats["accuracy"]<args.native_min_accuracy or native_stats["format_rate"]<args.native_min_format:
        reason="native quality/format gate failed"
    learned_stats={}; fixed_stats={}
    candidates=candidate_names(args.routing,len(model.model.layers)-2,args.target_active)
    if reason is None:
        for name in candidates:
            h=candidate_head(ckpt,model,args,revision,device,name)
            results["learned_"+name]=[generate_row(model,tokenizer,r,args,device,planner,head=h) for r in rows]
            learned_stats[name]=score(results["learned_"+name])
        for name,mask in fixed.items():
            results["fixed_"+name]=[generate_row(model,tokenizer,r,args,device,planner,mask=mask) for r in rows]
            fixed_stats[name]=score(results["fixed_"+name])
    l=choose(learned_stats,target=args.target_active,band=args.band)
    f=choose(fixed_stats,target=args.target_active,band=args.band,
             match_active=learned_stats[l]["active_fraction"] if l is not None else None)
    if reason is None and (l is None or f is None):
        reason="no learned/fixed candidate within matched compute-proxy band"
    return {"status":"DEV_SELECTED" if reason is None else "DEV_HOLD", "hold_reason":reason,
            "scope":scope,"study_config":config(args),"source":study_source(),
            "checkpoint":str(Path(args.checkpoint).resolve()),"checkpoint_sha256":digest(args.checkpoint),
            "train_seed":ckpt["seed"],"train_size":ckpt["used_examples"],
            "target_active":args.target_active,"band":args.band,"native_min_accuracy":args.native_min_accuracy,
            "native_min_format":args.native_min_format,"learned_candidates":candidates,"fixed_candidates":fixed,
            "native":native_stats,"learned":learned_stats,"fixed":fixed_stats,
            "selection":{"candidate":l,"fixed_name":f,
                         "fixed_mask":fixed[f] if f is not None else None},
            "raw":results}


def validate_selection(sel,args,ckpt):
    if sel["status"]!="DEV_SELECTED" or sel["source"]!=study_source():
        raise ValueError("Selection not ready/current")
    if sel["study_config"]!=config(args) or sel["checkpoint_sha256"]!=digest(args.checkpoint):
        raise ValueError("Selection/checkpoint or config mismatch")
    if sel["train_seed"]!=ckpt["seed"] or sel["train_size"]!=ckpt["used_examples"]:
        raise ValueError("Selection training scope mismatch")
    if sel["scope"]["dataset_split"]!="dev":
        raise ValueError("Selection must be DEV only")
    candidate=sel["selection"]["candidate"]
    f=sel["selection"]["fixed_name"]
    expected=candidate_names(args.routing,ckpt["num_layers"]-2,sel["target_active"])
    if (sel.get("learned_candidates")!=expected or candidate not in expected or
        f not in sel["fixed_candidates"] or sel["selection"]["fixed_mask"]!=sel["fixed_candidates"][f]):
        raise ValueError("Invalid frozen candidate")


def fixed_timing(model,tokenizer,rows,args,device,planner,head,mask,native_rows=None):
    all_rows=[]; skipped=[]
    native_map={r["id"]:r for r in native_rows} if native_rows is not None else None
    nmid=len(model.model.layers)-2
    for r in rows[:args.timing_prompts]:
        p=encode(tokenizer,r["prompt"],device)
        if native_map is not None:
            # Fixed-length replay is taken from the full-model continuation,
            # not from the compared method or artificially incremented IDs.
            tokens=native_map[r["id"]]["token_ids"][:args.timing_steps]
            if native_map[r["id"]]["decode_steps"]<args.timing_steps:
                skipped.append(r["id"]); continue
        else:
            tokens=replay_tokens(model,p,args.timing_steps)
        def trial(mode):
            if device.type=="cuda":
                sync(device); torch.cuda.reset_peak_memory_stats(device)
            _,s=run_fixed(model,p,tokens,mode=args.kv_mode,tap=args.tap,measure=True,
                routing=args.routing,head=head if mode=="learned" else None,
                masks=[mask]*len(tokens) if mode=="fixed" else None,
                kv_chunk_size=args.kv_chunk_size,kv_planner=planner)
            peak=({"allocated_bytes":torch.cuda.max_memory_allocated(device),
                   "reserved_bytes":torch.cuda.max_memory_reserved(device)} if device.type=="cuda" else None)
            active=(s.get("executed_middle",0)/(len(tokens)*nmid) if mode!="native" else 1.0)
            return s["decode_wall_seconds"],active,peak, {k:s.get(k,0) for k in (
                 "lazy_reconstructed_positions","lazy_materialization_calls","largest_projection_batch",
                 "peak_pending_hidden_bytes","pending_positions_at_end")}
        for mode in ("native","learned","fixed"): trial(mode)
        for rep in range(args.timing_repeats):
            order=["native","learned","fixed"]
            random.Random(EVAL_SEED+rep+len(all_rows)).shuffle(order)
            measured={mode:trial(mode) for mode in order}
            all_rows.append({"id":r["id"],"rep":rep,"order":order,
                             "seconds":{m:v[0] for m,v in measured.items()},
                             "active_fraction":{m:v[1] for m,v in measured.items()},
                             "peak_cuda_memory":{m:v[2] for m,v in measured.items()},
                             "kv_stats":{m:v[3] for m,v in measured.items()}})
    return {"fixed_decode_steps":args.timing_steps,"warmup_per_mode":1,"rows":all_rows,
            "requested_prompts":args.timing_prompts,"skipped_short_native_ids":skipped,
            "median_paired_learned_over_native":statistics.median(x["seconds"]["learned"]/x["seconds"]["native"] for x in all_rows) if all_rows else None,
            "median_paired_learned_over_fixed":statistics.median(x["seconds"]["learned"]/x["seconds"]["fixed"] for x in all_rows) if all_rows else None,
            "scope":("same native continuation prefix, fixed-length replay; prefill excluded; not free-generation throughput"
                     if native_map is not None else "synthetic token replay structural diagnostic only")}


def locked_test_scope(args, sel):
    """Check the campaign-wide freeze before reading the official test rows."""
    if not args.test_lock or not args.confirm_test or digest(args.test_lock)!=args.confirm_test:
        raise ValueError("Explicit exact Test-lock SHA256 required")
    lock=json.loads(Path(args.test_lock).read_text())
    if lock.get("schema")!="gsm8k_test_lock_v1" or lock.get("study_source")!=study_source():
        raise ValueError("Test-lock source mismatch")
    entries=lock.get("slots",[])
    pairs={(e["routing"],e["seed"]) for e in entries}
    expected={(r,s) for r in LAYERWISE_ROUTING_MODES for s in PRIMARY_SEEDS}
    if len(entries)!=len(expected) or pairs!=expected:
        raise ValueError("Incomplete Test-lock slots")
    if lock.get("test_sha256")!=GSM8K_SPLITS["test"][1] or args.limit_examples is not None:
        raise ValueError("Test must use the full frozen official split")
    for e in entries:
        if digest(e["checkpoint"])!=e["checkpoint_sha256"] or digest(e["selection"])!=e["selection_sha256"]:
            raise ValueError("Frozen artifact changed")
    matches=[e for e in entries if e["routing"]==args.routing and e["seed"]==sel["train_seed"]]
    e=matches[0]
    if e["checkpoint_sha256"]!=digest(args.checkpoint) or e["selection_sha256"]!=digest(args.selection):
        raise ValueError("Test artifact mismatch")
    if sel["scope"]["used_examples"]!=GSM8K_SPLITS["dev"][0]:
        raise ValueError("Test requires full DEV selection")
    raw=Path(args.dataset).read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    n,expected_sha=GSM8K_SPLITS["test"]
    if sha!=expected_sha: raise ValueError("Wrong Test bytes")
    rows=jsonl_bytes(raw); check_task_rows(rows)
    if len(rows)!=n: raise ValueError("Wrong Test length")
    return rows,{"task":"gsm8k","dataset_split":"test","dataset_sha256":sha,
                 "dataset_total_examples":n,"used_examples":n,"used_examples_sha256":sha,
                 "limit_examples":None}


def evaluate(model,tokenizer,args,revision,device,planner,ckpt,sel):
    validate_selection(sel,args,ckpt)
    is_test=args.action=="test"
    rows,scope=locked_test_scope(args,sel) if is_test else read_split(args.dataset,"pilot",args.limit_examples)
    h=candidate_head(ckpt,model,args,revision,device,sel["selection"]["candidate"])
    mask=sel["selection"]["fixed_mask"]
    modes={name:[] for name in ("native","learned","fixed")}
    for row in rows:
        for name in modes:
            modes[name].append(generate_row(model,tokenizer,row,args,device,planner,
                              head=h if name=="learned" else None,
                              mask=mask if name=="fixed" else None))
    summary={k:score(v) for k,v in modes.items()}
    learned=summary["learned"]["active_fraction"]; fixed=summary["fixed"]["active_fraction"]
    matched=(learned is not None and fixed is not None and abs(learned-fixed)<=sel["band"])
    return {"status":"TEST_FROZEN_EVALUATION" if is_test else "PILOT_DIAGNOSTIC_ONLY",
            "test_lock_sha256":args.confirm_test if is_test else None,"scope":scope,"study_config":config(args),
            "source":study_source(),"selection_sha256":digest(args.selection),
            "checkpoint_sha256":digest(args.checkpoint),"train_seed":ckpt["seed"],"train_size":ckpt["used_examples"],
            "summary":summary,"matched_active_proxy":matched,
            "learned_vs_native":paired_accuracy(modes["learned"],modes["native"]),
            "learned_vs_fixed":paired_accuracy(modes["learned"],modes["fixed"]),
            "timing":fixed_timing(model,tokenizer,rows,args,device,planner,h,mask,native_rows=modes["native"]),"raw":modes}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["native","select","evaluate","test"])
    p.add_argument("--model",default=MODEL); p.add_argument("--revision",default=REVISION)
    p.add_argument("--device",choices=["cpu","cuda"],required=True)
    p.add_argument("--dtype",choices=["float32","bfloat16","float16"],default="bfloat16")
    p.add_argument("--tap",choices=["pre_residual","post_residual"],default="post_residual")
    p.add_argument("--routing",choices=LAYERWISE_ROUTING_MODES,required=True)
    p.add_argument("--kv-mode",choices=["eager","lazy","batched"],default="batched")
    p.add_argument("--kv-chunk-size",type=int,default=128); add_kv_plan_arguments(p)
    p.add_argument("--checkpoint"); p.add_argument("--selection")
    p.add_argument("--test-lock"); p.add_argument("--confirm-test")
    p.add_argument("--dataset",required=True); p.add_argument("--limit-examples",type=int)
    p.add_argument("--max-new-tokens",type=int,default=512)
    p.add_argument("--seed",type=int,default=EVAL_SEED)
    p.add_argument("--target-active",type=float,default=.80)
    p.add_argument("--band",type=float,default=.05)
    p.add_argument("--native-min-accuracy",type=float,default=.20)
    p.add_argument("--native-min-format",type=float,default=.75)
    p.add_argument("--timing-prompts",type=int,default=0)
    p.add_argument("--timing-steps",type=int,default=32)
    p.add_argument("--timing-repeats",type=int,default=3)
    p.add_argument("--output",required=True)
    return p


def main():
    p=parser(); args=p.parse_args()
    if Path(args.output).exists(): p.error("Output exists")
    if args.seed!=EVAL_SEED or args.max_new_tokens<2 or args.kv_chunk_size<1:
        p.error("Invalid fixed evaluation seed/cap/chunk")
    if not 0<args.target_active-args.band<args.target_active+args.band<1:
        p.error("Invalid compute-proxy band")
    if not (0<=args.native_min_accuracy<=1 and 0<=args.native_min_format<=1):
        p.error("Invalid native quality gate")
    if args.timing_prompts<0 or args.timing_steps<1 or args.timing_repeats<1:
        p.error("Invalid timing settings")
    if args.action!="native" and not args.checkpoint: p.error("Checkpoint required")
    if args.action in ("evaluate","test") and not args.selection: p.error("Frozen DEV selection required")
    if args.action=="test" and (not args.test_lock or not args.confirm_test or digest(args.test_lock)!=args.confirm_test):
        p.error("Explicit exact Test-lock SHA256 required")
    args.prompt="Readiness"; args.decode_steps=2
    model,tok,_,rev,dev,dtype=load_model(args)
    planner=bind_kv_planner(model,args)
    if args.action=="native":
        rows,scope=read_split(args.dataset,"dev",args.limit_examples)
        generated=[generate_row(model,tok,row,args,dev,planner) for row in rows]
        stats=score(generated)
        passed=stats["accuracy"]>=args.native_min_accuracy and stats["format_rate"]>=args.native_min_format
        result={"status":"NATIVE_GATE_PASS" if passed else "NATIVE_GATE_HOLD",
                "scope":scope,"study_config":config(args),"source":study_source(),
                "native_min_accuracy":args.native_min_accuracy,"native_min_format":args.native_min_format,
                "native":stats,"raw":generated}
    else:
        ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
        validate_checkpoint(args,ckpt,model,rev,dev,planner)
        result=select(model,tok,args,rev,dev,planner,ckpt) if args.action=="select" else evaluate(
            model,tok,args,rev,dev,planner,ckpt,json.loads(Path(args.selection).read_text()))
    result["environment"]=metadata(model,args,rev,dev,dtype)
    save_new(args.output,result)
    print(result["status"])


if __name__=="__main__":
    main()
