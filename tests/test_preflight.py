import torch
from experiments.qwen3 import preflight
from experiments.qwen3.run import load_model,make_parser

def test_long_backlog_crosses_chunk_and_materializes_cache():
    torch.set_num_threads(1)
    a=make_parser().parse_args(["verify","--model","synthetic","--device","cpu","--dtype","float32",
                               "--decode-steps","7","--kv-mode","batched","--kv-chunk-size","2"])
    m,_,prompt,rev,dev,dtype=load_model(a)
    r=preflight.stress(m,prompt,a)
    assert r["status"]=="STRESS_PASS"
    assert r["pending_per_middle_layer"]==6
    assert r["runs"]["batched"]["stats"]["largest_projection_batch"]==2
    assert r["runs"]["batched"]["stats"]["lazy_reconstructed_positions"]==12
    assert r["runs"]["batched"]["peak_cuda_memory"] is None
