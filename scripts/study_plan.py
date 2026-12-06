"""Freeze and explicitly run a staged Qwen3/GSM8K pilot campaign.

Planning is CPU-only. Each execution is explicit; CUDA requires --allow-gpu.
The official Test requires a complete campaign lock and explicit hash confirmation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import math
import random
import statistics

from frozen_skip.task_data import GSM8K_SPLITS, jsonl_bytes
from frozen_skip.training_state import digest
from frozen_skip.qwen3_reference import LAYERWISE_ROUTING_MODES
from experiments.qwen3.study import MODEL, REVISION, PRIMARY_SEEDS, EVAL_SEED, study_source, save_new, score, choose, fixed_candidates, candidate_names

from experiments.qwen3.preflight import preflight_source

ROOT = Path(__file__).resolve().parents[1]
SIZES = (256, 1024, 4096, 6705)
STAGES = ("status", "verify", "preflight", "native", "train", "select", "pilot", "analyze", "freeze-test", "test", "analyze-test")


def sources():
    return {**preflight_source(), "scripts/study_plan.py":digest(__file__)}


def validate_data(directory):
    hashes = {}
    for role,(n,sha) in GSM8K_SPLITS.items():
        path = Path(directory)/f"{role}.jsonl"
        if digest(path)!=sha:
            raise ValueError(f"Dataset {role} hash mismatch")
        hashes[role]={"path":str(path.resolve()),"sha256":sha,"count":n}
    return hashes


def make_plan(data, run, *, device, dtype, train_size, dev_limit, pilot_limit, max_new_tokens,
              threads, chunk, timing_prompts, timing_steps, timing_repeats):
    if train_size not in SIZES or not 1<=dev_limit<=512 or not 1<=pilot_limit<=256:
        raise ValueError("Invalid prespecified data size")
    if max_new_tokens<2 or threads<1 or chunk<1 or not 0<=timing_prompts<=pilot_limit or timing_steps<1 or timing_repeats<1:
        raise ValueError("Invalid execution bounds")
    if device not in ("cpu","cuda") or dtype not in ("float32","bfloat16","float16"):
        raise ValueError("Invalid device/dtype")
    if device=="cpu" and dtype=="float16":
        raise ValueError("CPU FP16 is not a readiness target")
    data=Path(data).resolve(); run=Path(run).resolve()
    config={"data":str(data),"run":str(run),"device":device,"dtype":dtype,"train_size":train_size,
            "dev_limit":dev_limit,"pilot_limit":pilot_limit,"max_new_tokens":max_new_tokens,
            "threads":threads,"chunk":chunk,"timing_prompts":timing_prompts,"timing_steps":timing_steps,
            "timing_repeats":timing_repeats}
    return {"schema":"layerwise_pilot_campaign_v1","config":config,"source":sources(),
            "data":validate_data(data),"model":MODEL,"revision":REVISION,
            "seeds":list(PRIMARY_SEEDS),"eval_seed":EVAL_SEED,
            "training":{"epochs":1,"rollouts":4,"initial_on":.85,"exploration":.05,
                        "lr":.0001,"cost_weight":.02,"checkpoint_every":32},
            "selection":{"target_active":.80,"band":.05,"native_min_accuracy":.20,"native_min_format":.75},
            "slots":[{"id":f"{route}-{seed}","routing":route,"seed":seed}
                      for seed in PRIMARY_SEEDS for route in LAYERWISE_ROUTING_MODES],
            "claim_scope":"GSM8K pilot only; official Test locked, training cost proxy is executed middle fraction",
            "data_ladder":list(SIZES),"test_model_evaluation":False}


def read_plan(path):
    plan=json.loads(Path(path).read_text())
    if plan.get("schema")!="layerwise_pilot_campaign_v1":
        raise ValueError("Unknown plan schema")
    cfg=plan["config"]
    expected=make_plan(cfg["data"],cfg["run"],**{k:v for k,v in cfg.items() if k not in ("data","run")})
    if plan!=expected or Path(path).resolve()!=Path(cfg["run"])/"plan.json":
        raise ValueError("Plan, source, data, or location changed")
    return plan


def read_report(path,status):
    r=json.loads(Path(path).read_text())
    if r.get("status")!=status:
        raise ValueError(f"Expected {status} at {path}, got {r.get('status')}")
    return r


def common(p,routing="layerwise"):
    c=p["config"]
    return ["--model",p["model"],"--revision",p["revision"],"--device",c["device"],
            "--dtype",c["dtype"],"--tap","post_residual","--routing",routing,
            "--kv-mode","batched","--kv-chunk-size",str(c["chunk"])]


def paths(p,slot):
    run=Path(p["config"]["run"])/slot["id"]
    return {k:run/f for k,f in (("train","train.json"),("checkpoint","head.pt"),("resume","resume.pt"),
                                ("select","selection.json"),("pilot","pilot.json"),("test","test.json"))}


def command(p,stage,slot=None,confirm_test=None):
    c=p["config"]; root=Path(c["run"])
    run=[sys.executable,"-m","experiments.qwen3.run"]
    study=[sys.executable,"-m","experiments.qwen3.study"]
    shared=common(p,slot["routing"] if slot else "layerwise")
    quality=["--max-new-tokens",str(c["max_new_tokens"]),"--seed",str(p["eval_seed"])]
    sel=p["selection"]
    select_opts=["--target-active",str(sel["target_active"]),"--band",str(sel["band"]),
                 "--native-min-accuracy",str(sel["native_min_accuracy"]),"--native-min-format",str(sel["native_min_format"])]
    if stage=="verify":
        return run+["verify"]+shared+["--decode-steps","6","--output",str(root/"verify.json")]
    if stage=="preflight":
        return [sys.executable,"-m","experiments.qwen3.preflight"]+shared+[
            "--decode-steps",str(max(2,c["max_new_tokens"]-1)),"--dataset",p["data"]["dev"]["path"],
            "--output",str(root/"preflight.json")]
    if stage=="native":
        return study+["native"]+shared+quality+select_opts+["--dataset",p["data"]["dev"]["path"],
                  "--limit-examples",str(c["dev_limit"]),"--output",str(root/"native.json")]
    if slot is None: raise ValueError("Slot required")
    f=paths(p,slot); tr=p["training"]
    if stage=="train":
        cmd=run+["train"]+shared+["--seed",str(slot["seed"]),"--dataset",p["data"]["train"]["path"],
             "--limit-examples",str(c["train_size"]),"--max-new-tokens",str(c["max_new_tokens"]),
             "--epochs",str(tr["epochs"]),"--rollouts",str(tr["rollouts"]),"--initial-on",str(tr["initial_on"]),
             "--exploration",str(tr["exploration"]),"--lr",str(tr["lr"]),"--cost-weight",str(tr["cost_weight"]),
             "--checkpoint-every",str(tr["checkpoint_every"]),"--compact-records","--resume-state",str(f["resume"]),
             "--checkpoint",str(f["checkpoint"]),"--output",str(f["train"])]
        if f["resume"].exists(): cmd+=["--resume"]
        return cmd
    if stage=="select":
        return study+["select"]+shared+quality+select_opts+["--checkpoint",str(f["checkpoint"]),
              "--dataset",p["data"]["dev"]["path"],"--limit-examples",str(c["dev_limit"]),"--output",str(f["select"])]
    if stage=="pilot":
        return study+["evaluate"]+shared+quality+select_opts+["--checkpoint",str(f["checkpoint"]),
              "--selection",str(f["select"]),"--dataset",p["data"]["pilot"]["path"],"--limit-examples",str(c["pilot_limit"]),
              "--timing-prompts",str(c["timing_prompts"]),"--timing-steps",str(c["timing_steps"]),
              "--timing-repeats",str(c["timing_repeats"]),"--output",str(f["pilot"])]
    if stage=="test":
        return study+["test"]+shared+quality+select_opts+["--checkpoint",str(f["checkpoint"]),
              "--selection",str(f["select"]),"--dataset",p["data"]["test"]["path"],
              "--test-lock",str(root/"test_lock.json"),"--confirm-test",str(confirm_test),
              "--timing-prompts","0","--output",str(f["test"])]
    raise ValueError(stage)


def verify_gate(p):
    c=p["config"]; root=Path(c["run"])
    result=read_report(root/"verify.json","PASS")
    e=result["environment"]
    expected={"model_id":p["model"],"model_revision":p["revision"],"device":c["device"],
              "dtype":"torch."+c["dtype"],"routing":"layerwise","kv_mode":"batched","kv_chunk_size":c["chunk"]}
    if any(e.get(k)!=v for k,v in expected.items()) or not result.get("batched_checked") or result.get("tolerance_explicit_override"):
        raise ValueError("Verification config mismatch")
    receipt=json.loads((root/"verify_receipt.json").read_text())
    if receipt!={"report_sha256":digest(root/"verify.json"),"source":p["source"]}:
        raise ValueError("Verification receipt mismatch")


def preflight_gate(p):
    c=p["config"];root=Path(c["run"])
    r=read_report(root/"preflight.json","STRESS_PASS")
    e=r["environment"]
    expected={"model_id":p["model"],"model_revision":p["revision"],"device":c["device"],
              "dtype":"torch."+c["dtype"],"routing":"layerwise","tap":"post_residual",
              "kv_mode":"batched","kv_chunk_size":c["chunk"]}
    if (r["source"]!=preflight_source() or any(e.get(k)!=v for k,v in expected.items()) or
        r["decode_positions"]!=max(2,c["max_new_tokens"]-1) or
        r["scope_data"]["dataset_sha256"]!=p["data"]["dev"]["sha256"]):
        raise ValueError("Stress report identity mismatch")
    if not all(r[k] for k in ("cache_lengths_pass","pending_pass","chunk_pass","masks_match")):
        raise ValueError("Stress invariants failed")
    tol=5e-2 if c["dtype"] in ("bfloat16","float16") else 2e-4
    if r["absolute_tolerance"]!=tol or any(r[k] is None or not 0<=r[k]<=tol for k in ("max_abs_sampled_logits","max_abs_final_cache")):
        raise ValueError("Stress numerical gate failed")
    if c["device"]=="cuda" and any(not r["runs"][m]["peak_cuda_memory"] for m in ("eager","batched")):
        raise ValueError("GPU memory measurement missing")
    if json.loads((root/"preflight_receipt.json").read_text())!={"report_sha256":digest(root/"preflight.json"),"source":p["source"]}:
        raise ValueError("Stress receipt mismatch")


def scope_ok(report,role,p,limit):
    scope=report.get("scope",report)
    return (scope.get("dataset_split")==role and scope.get("dataset_sha256")==p["data"][role]["sha256"]
            and scope.get("used_examples")==limit)


def expected_ids(p,role,limit):
    return [r["id"] for r in jsonl_bytes(Path(p["data"][role]["path"]).read_bytes())[:limit]]


def study_config_ok(report,p,routing):
    e=report.get("study_config",{}); c=p["config"]
    want={"model":p["model"],"revision":p["revision"],"device":c["device"],"dtype":c["dtype"],"tap":"post_residual",
          "routing":routing,"kv_mode":"batched","kv_chunk_size":c["chunk"],"max_new_tokens":c["max_new_tokens"],"seed":p["eval_seed"]}
    return report.get("source")==study_source() and all(e.get(k)==v for k,v in want.items())


def native_gate(p):
    c=p["config"]; r=read_report(Path(c["run"])/"native.json","NATIVE_GATE_PASS")
    if not scope_ok(r,"dev",p,c["dev_limit"]) or not study_config_ok(r,p,"layerwise"):
        raise ValueError("Native gate identity mismatch")
    if [x["id"] for x in r["raw"]]!=expected_ids(p,"dev",c["dev_limit"]) or score(r["raw"])!=r["native"]:
        raise ValueError("Native raw rows mismatch")
    if r["native"]["accuracy"]<p["selection"]["native_min_accuracy"] or r["native"]["format_rate"]<p["selection"]["native_min_format"]:
        raise ValueError("Native gate failed")


def training_gate(p,slot):
    c=p["config"]; f=paths(p,slot)
    r=read_report(f["train"],"TRAINED_NOT_VALIDATED")
    env=r["environment"]
    if not scope_ok(r,"train",p,c["train_size"]) or not f["checkpoint"].is_file() or not r["updates"]:
        raise ValueError("Training incomplete")
    if env.get("routing")!=slot["routing"] or env.get("seed")!=slot["seed"] or r.get("completed_groups")!=r.get("total_groups") or r.get("total_groups")!=c["train_size"]:
        raise ValueError("Training identity mismatch")
    tr=p["training"]
    want={"epochs":tr["epochs"],"rollouts":tr["rollouts"],"max_new_tokens":c["max_new_tokens"],
          "lr":tr["lr"],"exploration":tr["exploration"],"initial_on":tr["initial_on"],
          "cost_weight":tr["cost_weight"],"allow_cost_only":False}
    if r.get("training_options")!=want or r.get("checkpoint_sha256")!=digest(f["checkpoint"]):
        raise ValueError("Training options or checkpoint bytes mismatch")
    expected_env={"model_id":p["model"],"model_revision":p["revision"],"device":c["device"],
                  "dtype":"torch."+c["dtype"],"tap":"post_residual","kv_mode":"batched","kv_chunk_size":c["chunk"]}
    if any(env.get(k)!=v for k,v in expected_env.items()):
        raise ValueError("Training runtime config mismatch")
    if r.get("source_signature")!={k:v for k,v in p["source"].items() if k.startswith("src/") or k=="experiments/qwen3/run.py"}:
        raise ValueError("Training source mismatch")
    return r


def selection_gate(p,slot):
    f=paths(p,slot); r=read_report(f["select"],"DEV_SELECTED")
    if not scope_ok(r,"dev",p,p["config"]["dev_limit"]) or not study_config_ok(r,p,slot["routing"]):
        raise ValueError("DEV selection identity mismatch")
    if r["train_seed"]!=slot["seed"] or r["train_size"]!=p["config"]["train_size"] or r["checkpoint_sha256"]!=digest(f["checkpoint"]):
        raise ValueError("Selected checkpoint identity mismatch")
    if any(r.get(k)!=v for k,v in p["selection"].items()):
        raise ValueError("Selection protocol changed")
    fixed=fixed_candidates(26,r["target_active"])
    candidates=candidate_names(slot["routing"],26,r["target_active"])
    if r.get("fixed_candidates")!=fixed or r.get("learned_candidates")!=candidates:
        raise ValueError("Selection candidate set changed")
    learned={name:r["raw"]["learned_"+name] for name in candidates}
    fixed_rows={name:r["raw"]["fixed_"+name] for name in fixed}
    ids=expected_ids(p,"dev",p["config"]["dev_limit"])
    for rows in [r["raw"]["native"],*learned.values(),*fixed_rows.values()]:
        if [x["id"] for x in rows]!=ids: raise ValueError("Selection row identity mismatch")
    ls={k:score(v) for k,v in learned.items()}
    fs={k:score(v) for k,v in fixed_rows.items()}
    if ls!=r["learned"] or fs!=r["fixed"] or score(r["raw"]["native"])!=r["native"]:
        raise ValueError("Selection summary mismatch")
    l=choose(ls,target=r["target_active"],band=r["band"])
    f_name=choose(fs,target=r["target_active"],band=r["band"],match_active=ls[l]["active_fraction"] if l else None)
    if l is None or f_name is None or r["selection"]!={"candidate":l,"fixed_name":f_name,"fixed_mask":fixed[f_name]}:
        raise ValueError("DEV winner mismatch")
    return r


def paired_multi_seed(results,other,*,seed=EVAL_SEED,draws=4000):
    # Prompt clusters shared across fixed trained seeds: not inference over the
    # full seed population. Report seed-specific differences separately.
    ds=[]; per_seed={}
    for seed_i in PRIMARY_SEEDS:
        a=results[("layerwise",seed_i)]["raw"]["learned"]
        if other=="native" or other=="fixed": b=results[("layerwise",seed_i)]["raw"][other]
        else: b=results[(other,seed_i)]["raw"]["learned"]
        ids=[x["id"] for x in a]
        if ids!=[x["id"] for x in b] or (ds and ids!=ds[0][0]): raise ValueError("Paired identities differ")
        d=[x["exact"]-y["exact"] for x,y in zip(a,b)]
        per_seed[str(seed_i)]=statistics.mean(d); ds.append((ids,d))
    d=[statistics.mean(xs) for xs in zip(*(a[1] for a in ds))]
    rng=random.Random(seed)
    sims=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(draws))
    return {"difference":statistics.mean(d),"ci95_percentile":[sims[int(.025*draws)],sims[min(draws-1,int(.975*draws))]],
            "per_seed":per_seed,"n_prompts":len(d),"fixed_training_seeds":list(PRIMARY_SEEDS),
            "scope":"paired prompt cluster bootstrap conditional on the three fixed seeds"}


def analyze(p,phase="pilot",lock_sha=None):
    if phase not in ("pilot","test"): raise ValueError("Invalid analysis phase")
    results={}; c=p["config"]
    limit=c["pilot_limit"] if phase=="pilot" else p["data"]["test"]["count"]
    expected_status="PILOT_DIAGNOSTIC_ONLY" if phase=="pilot" else "TEST_FROZEN_EVALUATION"
    for slot in p["slots"]:
        f=paths(p,slot); training_gate(p,slot); selection_gate(p,slot)
        r=read_report(f[phase],expected_status)
        if not scope_ok(r,phase,p,limit) or not study_config_ok(r,p,slot["routing"]):
            raise ValueError("Evaluation identity mismatch")
        if phase=="test" and r.get("test_lock_sha256")!=lock_sha:
            raise ValueError("Test-lock mismatch")
        if r["train_seed"]!=slot["seed"] or r["train_size"]!=c["train_size"] or r["checkpoint_sha256"]!=digest(f["checkpoint"]) or r["selection_sha256"]!=digest(f["select"]):
            raise ValueError("Pilot artifact mismatch")
        if set(r["raw"])!={"native","learned","fixed"} or any(len(v)!=limit for v in r["raw"].values()):
            raise ValueError("Incomplete paired pilot")
        for name,rows in r["raw"].items():
            if [x["id"] for x in rows]!=expected_ids(p,phase,limit) or score(rows)!=r["summary"][name]:
                raise ValueError("Malformed evaluation rows")
        results[(slot["routing"],slot["seed"])]=r
    contrasts={k:paired_multi_seed(results,k) for k in ("layerwise_current_only","layerwise_shared_only","layerwise_constant","fixed","native")}
    band=p["selection"]["band"]; target=p["selection"]["target_active"]
    matched=True
    for seed in PRIMARY_SEEDS:
        own=results[("layerwise",seed)]["summary"]["learned"]["active_fraction"]
        if own is None or not target-band<=own<=target+band: matched=False; continue
        for route in LAYERWISE_ROUTING_MODES:
            o=results[(route,seed)]["summary"]["learned"]["active_fraction"]
            matched=matched and o is not None and abs(own-o)<=band
        matched=matched and results[("layerwise",seed)]["matched_active_proxy"]
    primary=contrasts["layerwise_current_only"]["ci95_percentile"]
    native=contrasts["native"]["ci95_percentile"]
    fixed=contrasts["fixed"]["ci95_percentile"]
    decision=("PROMISING_PILOT" if matched and primary[0]>0 and native[0]>=-.02 and fixed[0]>=-.02
              else "UNCERTAIN_OR_BUDGET_MISMATCH")
    if phase=="test" and decision=="PROMISING_PILOT": decision="PASS_SCOPED_TEST_CONTRAST"
    return {"status":"PILOT_ANALYSIS_ONLY" if phase=="pilot" else "FROZEN_TEST_ANALYSIS",
            "decision":decision,"matched_compute_proxy":matched,
            "contrasts":contrasts,"primary":"two-input versus current-only",
            "rule":"Matched active fraction; lower CI > 0 vs current-only, >= -0.02 vs native and selected fixed; diagnostic only",
            "scope":"GSM8K only; active fraction is not actual compute/speed equivalence","config":c,
            "source":p["source"],"test_model_evaluation":phase=="test",
            "test_lock_sha256":lock_sha if phase=="test" else None}


def freeze_test(p):
    root=Path(p["config"]["run"]); c=p["config"]
    if c["dev_limit"]!=512 or c["pilot_limit"]!=256:
        raise ValueError("Test lock requires full DEV and PILOT")
    # The analysis must be complete and reproduced from all 12 raw reports.
    a=read_report(root/"analysis.json","PILOT_ANALYSIS_ONLY")
    if a!=analyze(p) or a["decision"]!="PROMISING_PILOT":
        raise ValueError("No complete promising pilot; keep Test locked")
    slots=[]
    for slot in p["slots"]:
        f=paths(p,slot); selection_gate(p,slot)
        slots.append({"routing":slot["routing"],"seed":slot["seed"],"checkpoint":str(f["checkpoint"]),
                      "checkpoint_sha256":digest(f["checkpoint"]),"selection":str(f["select"]),
                      "selection_sha256":digest(f["select"]),"pilot_sha256":digest(f["pilot"])})
    lock={"schema":"gsm8k_test_lock_v1","plan_sha256":digest(root/"plan.json"),
          "study_source":study_source(),"source":p["source"],"analysis_sha256":digest(root/"analysis.json"),
          "test_sha256":p["data"]["test"]["sha256"],"slots":slots}
    save_new(root/"test_lock.json",lock)
    print("TEST LOCK SHA256:",digest(root/"test_lock.json"))


def test_gate(p,confirm_test):
    root=Path(p["config"]["run"])
    f=root/"test_lock.json"
    if not confirm_test or digest(f)!=confirm_test: raise ValueError("Explicit exact Test-lock SHA256 required")
    lock=json.loads(f.read_text())
    if lock.get("schema")!="gsm8k_test_lock_v1" or lock.get("source")!=p["source"] or lock.get("plan_sha256")!=digest(root/"plan.json") or lock.get("analysis_sha256")!=digest(root/"analysis.json"):
        raise ValueError("Test lock identity mismatch")
    expected={(slot["routing"],slot["seed"]):slot for slot in p["slots"]}
    entries=lock["slots"]
    if len(entries)!=len(expected) or {(e["routing"],e["seed"]) for e in entries}!=set(expected):
        raise ValueError("Incomplete frozen slots")
    for e in entries:
        f=paths(p,expected[(e["routing"],e["seed"])])
        for role in ("checkpoint","selection","pilot"):
            path=f["select" if role=="selection" else role]
            if e[role+"_sha256"]!=digest(path): raise ValueError("Frozen artifact changed")
    return lock



def campaign_status(p):
    """Read saved reports / atomic training checkpoints on CPU; never run a model."""
    import torch
    from collections import Counter
    root=Path(p["config"]["run"])
    gates={}
    for name in ("verify","preflight","native"):
        path=root/(name+".json")
        gates[name]=json.loads(path.read_text()).get("status") if path.is_file() else "NOT_STARTED"
    slots=[]
    for slot in p["slots"]:
        f=paths(p,slot)
        row={"slot":slot["id"],"training":"NOT_STARTED","completed_groups":0,
             "total_groups":p["config"]["train_size"]*p["training"]["epochs"],
             "updates":0,"selection":"NOT_STARTED","pilot":"NOT_STARTED","test":"NOT_STARTED"}
        if f["train"].is_file():
            r=json.loads(f["train"].read_text())
            row.update(training=r["status"],completed_groups=r.get("completed_groups",0),
                       updates=r.get("updates",0))
            records=r.get("records",[])
        elif f["resume"].is_file():
            r=torch.load(f["resume"],map_location="cpu",weights_only=True)
            ident=r.get("identity",{})
            if (r.get("schema")!="rloo_group_resume_v1" or ident.get("seed")!=slot["seed"] or
                ident.get("data",{}).get("used_examples")!=p["config"]["train_size"] or
                ident.get("source")!={k:v for k,v in p["source"].items() if k.startswith("src/") or k=="experiments/qwen3/run.py"}):
                raise ValueError("Resume status identity mismatch")
            row.update(training="CHECKPOINTED",completed_groups=r["next_group"],updates=r["updates"])
            records=r["records"]
        else: records=[]
        row["skipped_groups"]=dict(Counter(x["skipped"] for x in records if "skipped" in x))
        rollouts=[x for record in records for x in record.get("rollouts",[])]
        if rollouts:
            row["observed_rollouts"]=len(rollouts)
            row["exact_rate"]=statistics.mean(x["exact"] for x in rollouts)
            row["mean_quality_proxy"]=statistics.mean(x["quality_proxy"] for x in rollouts)
            row["generated_tokens"]=sum(x.get("generated_tokens",0) for x in rollouts)
            row["mean_active_per_trajectory"]=statistics.mean(x["mean_active"] for x in rollouts)
        for key,role in (("selection","select"),("pilot","pilot"),("test","test")):
            if f[role].is_file(): row[key]=json.loads(f[role].read_text()).get("status")
        slots.append(row)
    return {"status":"OBSERVATION_ONLY","gates":gates,"slots":slots,
            "scope":"saved group boundaries only; no GPU or model execution"}

def execute(p,stage,slot_id,allow_gpu,dry_run=False,confirm_test=None):
    c=p["config"]; root=Path(c["run"])
    if stage=="status":
        print(json.dumps(campaign_status(p),indent=2)); return
    if stage in ("analyze","freeze-test","analyze-test"):
        if dry_run: print("Validate all 12 completed slots; no model execution"); return
        if stage=="analyze": save_new(root/"analysis.json",analyze(p))
        elif stage=="freeze-test": freeze_test(p)
        else:
            test_gate(p,confirm_test)
            save_new(root/"test_analysis.json",analyze(p,"test",confirm_test))
        return
    if c["device"]=="cuda" and not allow_gpu and not dry_run:
        raise ValueError("Explicit --allow-gpu required for CUDA execution")
    if stage not in ("verify","preflight","native"):
        slots=[s for s in p["slots"] if s["id"]==slot_id]
        if len(slots)!=1: raise ValueError("Explicit registered --slot required")
        slot=slots[0]
    else: slot=None
    cmd=command(p,stage,slot,confirm_test)
    if dry_run: print(json.dumps(cmd)); return
    if stage!="verify": verify_gate(p)
    if stage not in ("verify","preflight"): preflight_gate(p)
    if stage not in ("verify","preflight","native"): native_gate(p)
    if stage in ("select","pilot","test"): training_gate(p,slot)
    if stage in ("pilot","test"): selection_gate(p,slot)
    if stage=="test": test_gate(p,confirm_test)
    out=(root/f"{stage}.json") if slot is None else paths(p,slot)[stage]
    if out.exists(): raise FileExistsError(f"Refusing overwrite: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    env={**os.environ,"OMP_NUM_THREADS":str(c["threads"]),"MKL_NUM_THREADS":str(c["threads"]),"TOKENIZERS_PARALLELISM":"false"}
    if c["device"]=="cpu": env["CUDA_VISIBLE_DEVICES"]=""
    subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    if stage=="verify":
        read_report(out,"PASS")
        save_new(root/"verify_receipt.json",{"report_sha256":digest(out),"source":p["source"]})
        verify_gate(p)
    elif stage=="preflight":
        read_report(out,"STRESS_PASS")
        save_new(root/"preflight_receipt.json",{"report_sha256":digest(out),"source":p["source"]})
        preflight_gate(p)
    elif stage=="native": native_gate(p)
    elif stage=="train": training_gate(p,slot)
    elif stage=="select": selection_gate(p,slot)
    else: read_report(out,"TEST_FROZEN_EVALUATION" if stage=="test" else "PILOT_DIAGNOSTIC_ONLY")


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("plan")
    a.add_argument("--data",required=True); a.add_argument("--run",required=True)
    a.add_argument("--device",choices=["cpu","cuda"],required=True)
    a.add_argument("--dtype",default="bfloat16",choices=["float32","bfloat16","float16"])
    a.add_argument("--train-size",type=int,default=256,choices=SIZES)
    a.add_argument("--dev-limit",type=int,default=64); a.add_argument("--pilot-limit",type=int,default=64)
    a.add_argument("--max-new-tokens",type=int,default=512); a.add_argument("--threads",type=int,default=2)
    a.add_argument("--chunk",type=int,default=128); a.add_argument("--timing-prompts",type=int,default=8)
    a.add_argument("--timing-steps",type=int,default=32); a.add_argument("--timing-repeats",type=int,default=3)
    b=sub.add_parser("execute"); b.add_argument("--plan",required=True); b.add_argument("--stage",required=True,choices=STAGES)
    b.add_argument("--slot"); b.add_argument("--allow-gpu",action="store_true"); b.add_argument("--dry-run",action="store_true"); b.add_argument("--confirm-test")
    args=p.parse_args()
    if args.action=="plan":
        fields=vars(args).copy(); fields.pop("action")
        plan=make_plan(**fields); run=Path(plan["config"]["run"]); run.mkdir(parents=True,exist_ok=False)
        save_new(run/"plan.json",plan)
        print("PLAN ONLY; no model execution:",run/"plan.json")
        for slot in plan["slots"]: print(slot["id"])
    else: execute(read_plan(args.plan),args.stage,args.slot,args.allow_gpu,args.dry_run,args.confirm_test)


if __name__=="__main__": main()
