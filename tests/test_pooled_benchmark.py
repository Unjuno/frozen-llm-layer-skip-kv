"""Guard the workload and accounting used to judge deferred K/V batching."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.qwen3.bench_pooled_kv import (
    burst_masks, compare_replays, interleaved_orders, main,
)
from experiments.qwen3 import bench_pooled_kv as pooled_benchmark


def test_workload_reconstructs_bursts_and_keeps_unused_tail():
    masks = burst_masks(n_middle=3, backlog=4, cycles=2, tail=2)
    outstanding = [0, 0, 0]
    consumed = []
    for mask in masks:
        if all(mask):
            consumed.append(outstanding.copy())
        for index, on in enumerate(mask):
            outstanding[index] = 0 if on else outstanding[index] + 1
    assert consumed == [[4, 4, 4], [4, 4, 4]]
    assert outstanding == [2, 2, 2]
    assert len(masks) == 12


def test_interleaved_orders_are_reproducible_and_each_round_is_balanced():
    orders = interleaved_orders(42, 8)
    assert orders == interleaved_orders(42, 8)
    assert len({tuple(order) for order in orders}) > 1
    assert all(sorted(order) == ["batched", "eager", "lazy"] for order in orders)


def test_audit_compares_live_prefix_and_rejects_missing_required_cache():
    tensor = torch.arange(12, dtype=torch.float32).view(1, 1, 6, 2)
    masks = [[False], [True], [False], [False]]
    logits = torch.tensor([[[1.0, 0.0]]])
    reference = {"cache": [(tensor, tensor)] * 3, "logits": logits,
                 "stats": {"executed_masks": masks, "pending_positions_at_end": 0}}
    candidate = {"cache": [(tensor, tensor), (tensor[..., :4, :], tensor[..., :4, :]),
                            (tensor, tensor)], "logits": logits.clone(),
                 "stats": {"executed_masks": masks, "pending_positions_at_end": 2}}
    good = compare_replays(reference, candidate, [6, 4, 6], 2, 2e-4)
    assert good["pass"] and good["max_abs_cache"] == 0
    candidate["cache"][1] = (tensor[..., :3, :], tensor[..., :3, :])
    bad = compare_replays(reference, candidate, [6, 4, 6], 2, 2e-4)
    assert not bad["pass"] and not bad["cache_lengths_pass"]


def test_cpu_benchmark_exercises_real_flushes_and_reports_full_costs(tmp_path):
    output = tmp_path / "benchmark.json"
    assert main([
        "--model", "synthetic", "--device", "cpu", "--backlogs", "3",
        "--cycles", "2", "--tail", "1", "--kv-chunk-size", "2",
        "--warmup", "0", "--repeat", "2", "--output", str(output),
    ]) == 0
    result = json.loads(output.read_text())
    assert result["execution_kind"] == "CPU"
    row = result["rows"][0]
    assert row["numerical_status"] == "PASS"
    assert row["validated_baseline_over_batched_ratios"] is not None
    assert row["expected_reconstructed_positions"] == 12
    assert row["expected_pending_positions"] == 2
    for mode in ("lazy", "batched"):
        assert row["audit_stats"][mode]["lazy_reconstructed_positions"] == 12
        assert row["audit_stats"][mode]["pending_positions_at_end"] == 2
    assert row["audit_stats"]["batched"]["largest_projection_batch"] == 2
    assert all(row["timings"][mode]["trials"] == 2 for mode in ("eager", "lazy", "batched"))
    assert row["timing_scope"].startswith("decode including saving")


def test_benchmark_is_runnable_as_a_standalone_script():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "experiments/qwen3/bench_pooled_kv.py", "--help"],
        cwd=root, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "--kv-chunk-size" in result.stdout


def test_failed_numeric_gate_retains_timings_without_validated_speedup(tmp_path, monkeypatch):
    original_audit = pooled_benchmark.audit_replay

    def corrupt_batched_logits(model, prompt, tokens, masks, mode, head, args):
        result = original_audit(model, prompt, tokens, masks, mode, head, args)
        if mode == "batched":
            result["logits"] = result["logits"] + 1.0
        return result

    monkeypatch.setattr(pooled_benchmark, "audit_replay", corrupt_batched_logits)
    output = tmp_path / "failed.json"
    assert main([
        "--model", "synthetic", "--device", "cpu", "--backlogs", "1",
        "--cycles", "1", "--tail", "1", "--warmup", "0", "--repeat", "2",
        "--output", str(output),
    ]) == 2
    result = json.loads(output.read_text())
    assert result["status"] == "FAIL_NUMERIC_WITH_DIAGNOSTIC_TIMINGS"
    row = result["rows"][0]
    assert row["numerical_comparisons"]["lazy_vs_eager"]["pass"]
    assert not row["numerical_comparisons"]["batched_vs_eager"]["pass"]
    assert row["validated_baseline_over_batched_ratios"] is None
    assert row["timings"]["batched"]["trials"] == 2
