"""CPU-only structural study tests. Never evaluate official GSM8K Test."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from experiments.qwen3 import study
from scripts import study_plan as plan
from experiments.qwen3.run import load_model,make_parser
from frozen_skip.qwen3_reference import make_mask_head,initialize_mask_head

def test_selection_budget_and_fixed_masks():
    candidates=study.fixed_candidates(26,.8)
    assert candidates
    assert all(len(x)==26 and set(x)<={0,1} and 20<=sum(x)<=22 for x in candidates.values())
    rows={"bad_budget":{"accuracy":.9,"active_fraction":.90},
          "a":{"accuracy":.4,"active_fraction":.78},
          "b":{"accuracy":.5,"active_fraction":.83}}
    assert study.choose(rows,target=.8,band=.05)=="b"
    assert study.choose(rows,target=.8,band=.05,match_active=.76)=="a"
    assert study.choose({"bad":rows["bad_budget"]},target=.8,band=.05) is None

def test_score_and_pairing():
    rows=[dict(id="a",exact=1,valid_format=1,decode_steps=2,possible_middle=4,executed_middle=3,capped=0),
          dict(id="b",exact=0,valid_format=0,decode_steps=1,possible_middle=2,executed_middle=1,capped=1)]
    s=study.score(rows)
    assert s["accuracy"]==.5 and s["active_fraction"]==pytest.approx(4/6)
    assert study.paired_accuracy(rows,rows,draws=100)["ci95_percentile"]==[0,0]
    with pytest.raises(ValueError,match="identity"):
        study.paired_accuracy(rows,rows[::-1],draws=100)

class TinyTokenizer:
    eos_token_id=None
    def apply_chat_template(self,*a,**kw): return torch.tensor([[2,14,9,17]])
    def decode(self,*a,**kw): return "work\n#### 42"

def test_real_tiny_router_quality_and_timing():
    torch.set_num_threads(1)
    a=make_parser().parse_args(["verify","--model","synthetic","--device","cpu","--dtype","float32",
                               "--routing","layerwise","--kv-mode","batched","--kv-chunk-size","2"])
    m,_,_,rev,dev,dtype=load_model(a)
    a.max_new_tokens=3; a.timing_prompts=1; a.timing_steps=2; a.timing_repeats=1
    # Test actual autoregressive dispatch on random tiny Qwen3. The
    # synthetic tokenizer's exact answer is deliberate, not task evidence.
    m.generation_config.eos_token_id=None
    row={"id":"a","prompt":"p","answer":"#### 42"}
    h=make_mask_head(m.config.hidden_size,len(m.model.layers),routing="layerwise")
    initialize_mask_head(h,.75)
    n=len(m.model.layers)-2
    mask=[1]+[0]*(n-1)
    native=study.generate_row(m,TinyTokenizer(),row,a,dev,None)
    dynamic=study.generate_row(m,TinyTokenizer(),row,a,dev,None,head=h)
    fixed=study.generate_row(m,TinyTokenizer(),row,a,dev,None,mask=mask)
    assert native["exact"]==dynamic["exact"]==fixed["exact"]==1
    assert native["decode_steps"]==dynamic["decode_steps"]==fixed["decode_steps"]==2
    assert dynamic["executed_middle"]==2*n and fixed["executed_middle"]==2
    t=study.fixed_timing(m,TinyTokenizer(),[row],a,dev,None,h,mask)
    assert len(t["rows"])==1 and all(v>0 for v in t["rows"][0]["seconds"].values())

def fake_plan(monkeypatch,tmp_path,device="cuda"):
    monkeypatch.setattr(plan,"validate_data",lambda path:{r:{"path":str(tmp_path/f"{r}.jsonl"),"count":n,"sha256":sha}
                    for r,(n,sha) in plan.GSM8K_SPLITS.items()})
    return plan.make_plan(tmp_path,tmp_path/"run",device=device,dtype="bfloat16",train_size=256,
        dev_limit=64,pilot_limit=64,max_new_tokens=512,threads=2,chunk=128,
        timing_prompts=0,timing_steps=32,timing_repeats=1)

def test_plan_frozen_and_gpu_guard(monkeypatch,tmp_path):
    p=fake_plan(monkeypatch,tmp_path)
    root=Path(p["config"]["run"]); root.mkdir()
    path=root/"plan.json"; study.save_new(path,p)
    assert plan.read_plan(path)==p
    assert len(p["slots"])==12
    assert len({s["id"] for s in p["slots"]})==12
    cmd=plan.command(p,"train",p["slots"][0])
    assert "--compact-records" in cmd and "--resume-state" in cmd
    with pytest.raises(ValueError,match="allow-gpu"):
        plan.execute(p,"verify",None,False)
    with pytest.raises(ValueError,match="full DEV"):
        plan.freeze_test(p)
    with pytest.raises(FileNotFoundError):
        plan.execute(p,"train",p["slots"][0]["id"],True)
    p["training"]["lr"]=.123
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError,match="changed"):
        plan.read_plan(path)

def test_test_lock_blocks_before_dataset_read(tmp_path):
    a=SimpleNamespace(test_lock=None,confirm_test=None,limit_examples=None,dataset=str(tmp_path/"absent"))
    with pytest.raises(ValueError,match="SHA256"):
        study.locked_test_scope(a,{})
    lock=tmp_path/"lock.json"
    study.save_new(lock,{"schema":"gsm8k_test_lock_v1","study_source":study.study_source(),"slots":[]})
    a.test_lock=str(lock);a.confirm_test=study.digest(lock)
    with pytest.raises(ValueError,match="slots"):
        study.locked_test_scope(a,{})


def test_constant_ranked_candidates_exact_cardinality():
    torch.set_num_threads(1)
    a=make_parser().parse_args(["verify","--model","synthetic","--device","cpu","--dtype","float32",
                               "--routing","layerwise_constant"])
    m,_,_,rev,dev,dtype=load_model(a)
    a.target_active=.8
    h=make_mask_head(m.config.hidden_size,len(m.model.layers),routing="layerwise_constant")
    initialize_mask_head(h,.85)
    from experiments.qwen3.run import head_checkpoint
    c=head_checkpoint(h,m,a,rev)
    assert study.candidate_names(a.routing,26,.8)==["topk_20","topk_21","topk_22"]
    z=study.candidate_head(c,m,a,rev,dev,"topk_1")
    # Equal bias ties are broken in favor of earlier layers.
    assert [x.bias.item()>0 for x in z.heads]==[True,False]


def test_timing_native_prefix_and_short_skip():
    torch.set_num_threads(1)
    a=make_parser().parse_args(["verify","--model","synthetic","--device","cpu","--dtype","float32"])
    m,_,_,rev,dev,dtype=load_model(a)
    a.timing_prompts=2; a.timing_steps=2; a.timing_repeats=1
    h=make_mask_head(m.config.hidden_size,len(m.model.layers))
    initialize_mask_head(h,.75)
    rows=[{"id":"a","prompt":"p"},{"id":"b","prompt":"q"}]
    native=[{"id":"a","decode_steps":2,"token_ids":[2,3,4]},{"id":"b","decode_steps":1,"token_ids":[2,3]}]
    out=study.fixed_timing(m,TinyTokenizer(),rows,a,dev,None,h,[1,0],native_rows=native)
    assert out["skipped_short_native_ids"]==["b"]
    assert len(out["rows"])==1
    assert out["rows"][0]["active_fraction"]=={"native":1.,"fixed":.5,"learned":1.}


def test_campaign_status_no_model_execution(monkeypatch,tmp_path):
    p=fake_plan(monkeypatch,tmp_path)
    report=plan.campaign_status(p)
    assert report["status"]=="OBSERVATION_ONLY"
    assert all(x["training"]=="NOT_STARTED" for x in report["slots"])
    assert len(report["slots"])==12
    assert report["gates"]["preflight"]=="NOT_STARTED"


def test_select_and_pilot_full_structural_path(monkeypatch,tmp_path):
    torch.set_num_threads(1)
    a=study.parser().parse_args(["select","--model","synthetic","--device","cpu","--dtype","float32",
        "--routing","layerwise","--checkpoint",str(tmp_path/"head.pt"),"--dataset","fixture",
        "--output",str(tmp_path/"sel.json"),"--max-new-tokens","3","--target-active",".5",
        "--band",".10","--native-min-accuracy","0","--native-min-format","0"])
    a.prompt="fixture";a.decode_steps=2
    m,_,_,rev,dev,dtype=load_model(a)
    m.generation_config.eos_token_id=None
    h=make_mask_head(m.config.hidden_size,len(m.model.layers),routing="layerwise")
    with torch.no_grad():
        for i,layer in enumerate(h.heads):
            layer.weight.zero_();layer.bias.fill_(1.0 if i==0 else -1.0)
    from experiments.qwen3.run import head_checkpoint
    c=head_checkpoint(h,m,a,rev,seed=study.PRIMARY_SEEDS[0],used_examples=1)
    torch.save(c,a.checkpoint)
    def split(path,role,limit):
        return [{"id":role+"-row","prompt":"p","answer":"#### 42"}], {"dataset_split":role,"used_examples":1}
    monkeypatch.setattr(study,"read_split",split)
    sel=study.select(m,TinyTokenizer(),a,rev,dev,None,c)
    assert sel["status"]=="DEV_SELECTED"
    study.save_new(a.output,sel)
    a.action="evaluate"; a.selection=a.output
    result=study.evaluate(m,TinyTokenizer(),a,rev,dev,None,c,sel)
    assert result["status"]=="PILOT_DIAGNOSTIC_ONLY"
    assert result["matched_active_proxy"]
    assert result["summary"]["learned"]["active_fraction"]==.5
    assert result["learned_vs_native"]["difference"]==0
    bad=json.loads(json.dumps(sel));bad["selection"]["candidate"]="bad"
    with pytest.raises(ValueError,match="Invalid frozen"):
        study.validate_selection(bad,a,c)
