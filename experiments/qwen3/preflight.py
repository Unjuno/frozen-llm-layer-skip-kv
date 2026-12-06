"""Bounded-memory fixed-path stress test, before launching a study.

Exercise a full-horizon all-OFF backlog and its final re-entry, comparing
Eager and Batched with the same saved inputs. Only a few logits and the final
KV caches are kept on CPU. GPU allocator measurements are observational, not
a worst-case memory bound or a throughput result.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import resource
import time
import torch
from transformers import DynamicCache

from experiments.qwen3.run import load_model, replay_tokens, sync, metadata
from experiments.qwen3.study import MODEL, REVISION, EVAL_SEED, encode, read_split, save_new, study_source
from frozen_skip.qwen3_reference import Qwen3ReferenceRouter
from frozen_skip.training_state import digest


def preflight_source():
    return {**study_source(),"experiments/qwen3/preflight.py":digest(__file__)}


@torch.no_grad()
def replay(model, prompt, tokens, args, mode):
    if len(tokens)<2:
        raise ValueError("Need a skip and re-entry")
    device=prompt.device
    nmid=len(model.model.layers)-2
    cache=DynamicCache(config=model.config)
    sample_at={0,len(tokens)-2,len(tokens)-1}
    sampled=[]
    memory=None
    if device.type=="cuda":
        sync(device); torch.cuda.reset_peak_memory_stats(device)
        free,total=torch.cuda.mem_get_info(device)
        memory={"free_before_bytes":free,"device_total_bytes":total}
    sync(device); started=time.perf_counter()
    model(input_ids=prompt,past_key_values=cache,use_cache=True,logits_to_keep=1)
    router=Qwen3ReferenceRouter(model, mode=mode, tap=args.tap, routing=args.routing,
                               deterministic=True,kv_chunk_size=args.kv_chunk_size)
    with router:
        for i,token in enumerate(tokens):
            router.begin_decode([int(i==len(tokens)-1)]*nmid)
            out=model(input_ids=torch.tensor([[token]],device=device),past_key_values=cache,
                      use_cache=True,logits_to_keep=1)
            router.end_decode()
            if i in sample_at:
                sampled.append(out.logits[:,-1,:].detach().float().cpu())
    sync(device)
    elapsed=time.perf_counter()-started
    if memory is not None:
        memory.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      free_after_bytes=torch.cuda.mem_get_info(device)[0])
    stats=router.stats_dict()
    return {"logits":sampled,"cache":[(layer.keys.detach().cpu(),layer.values.detach().cpu()) for layer in cache.layers],
            "stats":stats,"wall_seconds":elapsed,"peak_cuda_memory":memory,
            "process_peak_rss_kib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def max_abs(a,b):
    if a.shape!=b.shape:
        return None
    a,b=a.float(),b.float()
    if not (torch.isfinite(a).all().item() and torch.isfinite(b).all().item()):
        return None
    return float((a-b).abs().max())


def stress(model,prompt,args):
    tokens=replay_tokens(model,prompt,args.decode_steps)
    eager=replay(model,prompt,tokens,args,"eager")
    batched=replay(model,prompt,tokens,args,"batched")
    tol=5e-2 if next(model.parameters()).dtype in (torch.float16,torch.bfloat16) else 2e-4
    expected=prompt.shape[-1]+len(tokens)
    lengths=[]; cache_errors=[]
    for pair_ref,pair_batch in zip(eager["cache"],batched["cache"]):
        lengths.append([int(x.shape[-2]) for x in (*pair_ref,*pair_batch)])
        cache_errors.extend(max_abs(x,y) for x,y in zip(pair_ref,pair_batch))
    logit_errors=[max_abs(x,y) for x,y in zip(eager["logits"],batched["logits"])]
    numeric=all(x is not None and x<=tol for x in cache_errors+logit_errors)
    es,bs=eager["stats"],batched["stats"]
    nmid=len(model.model.layers)-2
    lengths_ok=(len(lengths)==len(model.model.layers) and all(v==[expected]*4 for v in lengths))
    pending_ok=bs["pending_positions_at_end"]==0 and bs["lazy_reconstructed_positions"]==(len(tokens)-1)*nmid
    batch_ok=bs["largest_projection_batch"]==min(args.kv_chunk_size,len(tokens)-1)
    masks_ok=es["executed_masks"]==bs["executed_masks"]
    summary={}
    for name,r in (("eager",eager),("batched",batched)):
        summary[name]={k:r[k] for k in ("wall_seconds","peak_cuda_memory","process_peak_rss_kib_linux")}
        summary[name]["stats"]={k:v for k,v in r["stats"].items() if k!="executed_masks"}
    return {"status":"STRESS_PASS" if numeric and lengths_ok and pending_ok and batch_ok and masks_ok else "STRESS_FAIL",
            "decode_positions":len(tokens),"prompt_tokens":prompt.shape[-1],"pending_per_middle_layer":len(tokens)-1,
            "sampled_logit_positions":sorted({0,len(tokens)-2,len(tokens)-1}),
            "max_abs_sampled_logits":max(logit_errors) if all(x is not None for x in logit_errors) else None,
            "max_abs_final_cache":max(cache_errors) if all(x is not None for x in cache_errors) else None,
            "absolute_tolerance":tol,"cache_lengths_pass":lengths_ok,"pending_pass":pending_ok,
            "chunk_pass":batch_ok,"masks_match":masks_ok,"runs":summary,
            "scope":"forced long backlog, final cache and three sampled logit positions; not all routes, training memory, or speed claims"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default=MODEL);p.add_argument("--revision",default=REVISION)
    p.add_argument("--device",required=True,choices=["cpu","cuda"])
    p.add_argument("--dtype",default="bfloat16",choices=["float32","bfloat16","float16"])
    p.add_argument("--tap",default="post_residual",choices=["post_residual","pre_residual"])
    p.add_argument("--routing",default="layerwise",choices=["layerwise"])
    p.add_argument("--kv-mode",default="batched",choices=["batched"])
    p.add_argument("--kv-chunk-size",type=int,default=128)
    p.add_argument("--decode-steps",type=int,default=511)
    p.add_argument("--seed",type=int,default=EVAL_SEED)
    p.add_argument("--dataset",required=True);p.add_argument("--output",required=True)
    args=p.parse_args()
    if args.decode_steps<2 or args.kv_chunk_size<1 or Path(args.output).exists():
        p.error("Invalid bounds or output exists")
    args.prompt="Readiness"
    model,tok,_,rev,dev,dtype=load_model(args)
    # Choose longest DEV prompt by token length only; no Test and no answer use.
    rows,scope=read_split(args.dataset,"dev",None)
    chosen=max(((encode(tok,row["prompt"],"cpu").shape[-1],row) for row in rows),
               key=lambda pair:pair[0])[1]
    prompt=encode(tok,chosen["prompt"],dev)
    r=stress(model,prompt,args)
    r.update(source=preflight_source(),scope_data=scope,prompt_id=chosen["id"],
             environment=metadata(model,args,rev,dev,dtype))
    save_new(args.output,r)
    print(r["status"])
    if r["status"]!="STRESS_PASS": raise SystemExit(2)


if __name__=="__main__": main()
