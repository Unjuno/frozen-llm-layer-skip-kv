"""Independent replay validates complete cache semantics and performance admission."""
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.qwen3 import bench_kv_planner, calibrate_kv


@pytest.fixture
def profile_path(tmp_path):
    output = tmp_path / "calibration.json"
    assert calibrate_kv.main(["--max-size", "3", "--warmup", "0", "--repeat", "7",
                              "--output", str(output)]) == 0
    return output


@pytest.mark.parametrize("ratio,expected", [(0.8, "PASS"), (1.2, "FAIL"), (1.0, "UNCERTAIN")])
def test_predeclared_exploratory_interval_decision(ratio, expected):
    result = bench_kv_planner.performance_decision(
        [1.0] * 7, [ratio] * 7, numerical_pass=True, seed=42)
    assert result["status"] == expected
    assert result["bootstrap_95_interval"] == [ratio, ratio]
    invalid = bench_kv_planner.performance_decision(
        [1.0] * 7, [ratio] * 7, numerical_pass=False, seed=42)
    assert invalid["status"] == "INVALID_NUMERIC"


def test_held_out_replay_audits_cache_and_separate_chunk_loop(profile_path, tmp_path):
    output = tmp_path / "benchmark.json"
    assert bench_kv_planner.main([
        "--profile", str(profile_path), "--backlogs", "4", "--cycles", "1", "--tail", "1",
        "--kv-chunk-size", "3", "--warmup", "0", "--repeat", "7",
        "--flush-diagnostics", "--output", str(output),
    ]) == 0
    result = json.loads(output.read_text())
    assert result["held_out"]["token_shift"] == 11
    assert not result["held_out"]["calibration_timings_reused"]
    row = result["rows"][0]
    assert row["numerical_status"] == "PASS"
    assert row["expected_reconstructed_positions"] == 8
    assert row["expected_pending_positions"] == 2
    assert row["validated_baseline_over_planned_ratios"] is not None
    assert row["audit_stats"]["planned"]["planned_materializations"] == 2
    assert row["audit_stats"]["planned"]["deferred_cache_updates"] == 2
    assert row["audit_stats"]["lazy"]["deferred_cache_updates"] == 8
    assert all(row["timings"][mode]["trials"] == 7 for mode in bench_kv_planner.MODES)
    assert sum(row["plans"]["1"]["chunks"]) == 4
    assert row["flush_model_diagnostic"]["observed_chunk_loop"]["trials"] == 7
    assert row["performance_decision"]["paired_trials"] == 7


def test_numeric_failure_invalidates_performance_decision(profile_path, tmp_path, monkeypatch):
    original = bench_kv_planner.audit_replay

    def corrupt_planned(*args, **kwargs):
        result = original(*args, **kwargs)
        if args[4] == "planned":
            result["logits"] = result["logits"] + 1
        return result

    monkeypatch.setattr(bench_kv_planner, "audit_replay", corrupt_planned)
    output = tmp_path / "failed.json"
    assert bench_kv_planner.main([
        "--profile", str(profile_path), "--backlogs", "1", "--cycles", "1", "--tail", "0",
        "--warmup", "0", "--repeat", "7", "--output", str(output),
    ]) == 2
    result = json.loads(output.read_text())
    row = result["rows"][0]
    assert row["validated_baseline_over_planned_ratios"] is None
    assert row["performance_decision"]["status"] == "INVALID_NUMERIC"
    assert row["timings"]["planned"]["trials"] == 7


def test_validation_requires_seven_pairs():
    with pytest.raises(SystemExit) as failure:
        bench_kv_planner.main(["--profile", "unused.json", "--repeat", "6"])
    assert failure.value.code == 2
