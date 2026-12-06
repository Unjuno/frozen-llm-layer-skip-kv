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
