"""Calibration measures the execution copy path and rejects bad numerical choices."""
import json
from pathlib import Path
import statistics
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.qwen3 import calibrate_kv
from experiments.qwen3.run import load_model
from frozen_skip.kv_planner import BoundKVPlanner, check_certificate, runtime_signature
from frozen_skip.qwen3_reference import Qwen3ReferenceRouter


@pytest.fixture
def loaded():
    args = calibrate_kv.make_parser().parse_args([])
    torch.set_num_threads(1)
    model, _, prompt, _, _, _ = load_model(args)
    return model, prompt


def test_actual_pending_inputs_are_shared_only_on_identity_path(loaded):
    model, prompt = loaded
    router, metadata = calibrate_kv.collect_pending_inputs(model, prompt, 3)
    assert metadata["kind"] == "actual_all_off_decode"
    assert metadata["collection_stats"]["pending_hidden_clones"] == 3
    assert metadata["collection_stats"]["pending_positions_at_end"] == 6
    assert all(not any(mask) for mask in metadata["collection_stats"]["executed_masks"])
    assert router.pending[1][0] is router.pending[2][0]
    assert router.pending[1][0] is not router.pending[1][1]
    assert [int(row.cache_pos.item()) for row in router.pending[1]] == [4, 5, 6]
    keys1, _ = calibrate_kv.rowwise_reference(router, 1, router.pending[1])
    keys2, _ = calibrate_kv.rowwise_reference(router, 2, router.pending[2])
    # Shared residuals must still be projected with different layer parameters.
    assert not torch.equal(keys1, keys2)


def test_profile_uses_same_projection_copy_path_and_exports_exact_table(loaded, monkeypatch):
    model, prompt = loaded
    original = Qwen3ReferenceRouter._project_pending_into
    calls = []

    def observe(self, index, chunk, keys, values, start):
        calls.append((index, len(chunk), start))
        return original(self, index, chunk, keys, values, start)

    monkeypatch.setattr(Qwen3ReferenceRouter, "_project_pending_into", observe)
    profile = calibrate_kv.calibrate(model, prompt, sizes=[1, 2, 3], warmups=0, repeats=7)
    assert len(calls) == 2 * 3 * (1 + 7)
    assert profile["runtime"] == runtime_signature(model)
    assert profile["bindable"] and profile["status"] == "PASS_NUMERICAL_ADMISSION"
    assert [layer["layer_index"] for layer in profile["layers"]] == [1, 2]
    for layer in profile["layers"]:
        assert [row["size"] for row in layer["choices"]] == [1, 2, 3]
        for row in layer["choices"]:
            assert len(row["raw_ns"]) == 7
            assert row["mean_ns"] == round(statistics.mean(row["raw_ns"]))
            assert row["median_ns"] == round(statistics.median(row["raw_ns"]))
            assert row["scratch_bytes"] == sum(row["components_bytes"].values())
            assert row["numerical_pass"]
            assert row["numerical_error"]["key"]["worst_location"]["axes"][2] == "position"
    bound = BoundKVPlanner(profile, model, max_tokens=32, max_chunk_size=3)
    certificate = bound.planners[1].certificate(32)
    assert check_certificate(certificate)
    assert sum(certificate["chunks"]) == 32
    assert profile["workspace"]["hard_device_memory_guarantee"] is False
    assert "NOT" in profile["calibration"]["p90_scope"]


def test_bad_candidate_is_recorded_and_excluded_from_plans(loaded, monkeypatch):
    model, prompt = loaded
    original = Qwen3ReferenceRouter._project_pending_into

    def corrupt_two(self, index, chunk, keys, values, start):
        original(self, index, chunk, keys, values, start)
        if len(chunk) == 2:
            keys[:, :, start:start + 2, :].add_(1)

    monkeypatch.setattr(Qwen3ReferenceRouter, "_project_pending_into", corrupt_two)
    profile = calibrate_kv.calibrate(model, prompt, sizes=[1, 2], warmups=0, repeats=7)
    assert profile["status"] == "PARTIAL_NUMERICAL_ADMISSION"
    for layer in profile["layers"]:
        rejected = layer["choices"][1]
        assert not rejected["numerical_pass"]
        assert rejected["numerical_error"]["key"]["max_abs"] > 0.9
        assert rejected["trials"] == 7  # retain diagnostics; do not conceal failures
    bound = BoundKVPlanner(profile, model, max_tokens=4)
    assert bound.plan(1, 4).chunks == (1, 1, 1, 1)


def test_size_one_failure_prevents_certificate_admission(loaded, monkeypatch):
    model, prompt = loaded
    original = Qwen3ReferenceRouter._project_pending_into

    def corrupt_one(self, index, chunk, keys, values, start):
        original(self, index, chunk, keys, values, start)
        values[:, :, start:start + len(chunk), :].fill_(float("nan"))

    monkeypatch.setattr(Qwen3ReferenceRouter, "_project_pending_into", corrupt_one)
    profile = calibrate_kv.calibrate(model, prompt, sizes=[1], warmups=0, repeats=7)
    assert not profile["bindable"]
    assert profile["status"] == "FAIL_SIZE_ONE_ADMISSION"
    with pytest.raises(ValueError, match="no numerically admitted"):
        BoundKVPlanner(profile, model, max_tokens=4)


def test_calibration_cli_saves_profile_and_real_measurement_certificate(tmp_path):
    output, certificate = tmp_path / "profile.json", tmp_path / "certificate.json"
    assert calibrate_kv.main([
        "--max-size", "2", "--warmup", "0", "--repeat", "7", "--output", str(output),
        "--certificate-output", str(certificate), "--certificate-tokens", "32",
    ]) == 0
    data = json.loads(output.read_text())
    proof = json.loads(certificate.read_text())
    assert data["inputs"]["decode_tokens"] == 2
    assert check_certificate(proof)
    assert proof["tokens"] == 32
    assert proof["provenance"]["layer_index"] == 1


def test_calibration_requires_minimum_repeats_and_measured_size_one():
    with pytest.raises(SystemExit) as failure:
        calibrate_kv.main(["--repeat", "6"])
    assert failure.value.code == 2
    with pytest.raises(SystemExit) as failure:
        calibrate_kv.main(["--sizes", "2,4"])
    assert failure.value.code == 2


def test_calibration_is_runnable_as_a_standalone_script():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "experiments/qwen3/calibrate_kv.py", "--help"],
                            cwd=root, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "--certificate-output" in result.stdout
