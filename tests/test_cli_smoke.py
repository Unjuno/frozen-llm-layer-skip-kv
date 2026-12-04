"""Offline CLI plumbing for calibrated plans; fixture costs are not measurements."""
import json
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.qwen3 import evaluate, run
from frozen_skip.kv_planner import KERNEL_CONTRACT, PROFILE_SCHEMA, runtime_signature
from frozen_skip.qwen3_reference import make_mask_head
from scripts import run_pilot


@pytest.fixture
def planned_model(tmp_path):
    torch.set_num_threads(1)
    profile_path = tmp_path / "fixture_costs.json"
    args = run.make_parser().parse_args([
        "verify", "--model", "synthetic", "--device", "cpu", "--dtype", "float32",
        "--decode-steps", "7", "--kv-mode", "batched", "--kv-chunk-size", "3",
        "--kv-plan-profile", str(profile_path), "--kv-plan-max-tokens", "16",
        "--kv-workspace-budget-bytes", "300", "--kv-cost-objective", "p90",
        "--output", str(tmp_path / "verification.json"),
    ])
    model, _, prompt, revision, device, dtype = run.load_model(args)
    # Deliberately non-monotone fake costs exercise the planner integration.
    # They are used only by unit tests and never emitted as calibration results.
    profile = {
        "schema_version": PROFILE_SCHEMA, "kernel_contract": KERNEL_CONTRACT,
        "runtime": runtime_signature(model),
        "layers": [{"layer_index": index, "choices": [
            {"size": size, "mean_ns": cost, "p90_ns": cost + 2,
             "scratch_bytes": size * 100, "numerical_pass": True}
            for size, cost in ((1, 10), (2, 11), (3, 30))]}
            for index in range(1, len(model.model.layers) - 1)],
    }
    profile_path.write_text(json.dumps(profile))
    return args, model, prompt, revision, device, dtype


def test_planned_verify_binds_once_and_keeps_all_reference_paths(planned_model, monkeypatch):
    args, model, prompt, revision, device, dtype = planned_model
    original_loader = run.load_bound_planner
    loads = []

    def record_load(*values, **options):
        loads.append(options)
        return original_loader(*values, **options)

    monkeypatch.setattr(run, "load_bound_planner", record_load)
    planner = run.bind_kv_planner(model, args)
    run.verify(model, prompt, revision, device, dtype, args)
    assert run.bind_kv_planner(model, args) is planner
    assert loads == [{"budget_bytes": 300, "max_tokens": 16,
                      "max_chunk_size": 3, "objective": "p90"}]
    result = json.loads(open(args.output).read())
    assert result["status"] == "PASS"
    assert result["reference_tolerance"] == 2e-4
    assert result["planned_batched_checked"] and result["batched_checked"]
    for key in ("eager_vs_lazy_fixed_replay", "eager_vs_batched_fixed_replay",
                "eager_vs_planned_batched_fixed_replay"):
        assert len(result[key]) == 6 and all(row["pass"] for row in result[key])
    burst = next(row for row in result["eager_vs_planned_batched_fixed_replay"]
                 if row["case"] == "off_then_resume")
    assert burst["batched_stats"]["planned_materializations"] > 0
    assert result["feature_selected_eager_vs_planned_batched"]["masks_match"]
    assert result["environment"]["kv_planner"]["objective"] == "p90"
    assert result["environment"]["kv_plan_max_tokens"] == 16
    args.kv_cost_objective = "mean"
    with pytest.raises(ValueError, match="already bound"):
        run.bind_kv_planner(model, args)


def test_planned_tolerance_does_not_relax_lazy_reference(planned_model, monkeypatch):
    args, model, prompt, revision, device, dtype = planned_model
    args.tolerance = 1.0
    original = run.run_fixed

    def corrupt_reference(*values, **options):
        logits, stats = original(*values, **options)
        if options.get("mode") == "lazy":
            assert options.get("kv_planner") is None
            logits = logits + 0.01
        return logits, stats

    monkeypatch.setattr(run, "run_fixed", corrupt_reference)
    with pytest.raises(SystemExit) as error:
        run.verify(model, prompt, revision, device, dtype, args)
    assert error.value.code == 2
    result = json.loads(open(args.output).read())
    assert result["reference_tolerance"] == 2e-4
    assert result["batched_tolerance"] == 1.0
    assert result["status"] == "FAIL"
    assert all(row["pass"] for row in result["eager_vs_planned_batched_fixed_replay"])


def test_checkpoint_records_profile_and_evaluation_execution_changes(planned_model, tmp_path):
    args, model, _, revision, _, _ = planned_model
    head = make_mask_head(model.config.hidden_size, len(model.model.layers))
    payload = run.head_checkpoint(head, model, args, revision)
    path = tmp_path / "head.pt"
    run.write_head_checkpoint(path, payload)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    planner = run.bind_kv_planner(model, args)
    assert payload["training_kv_planner"] == planner.metadata()
    assert payload["training_kv_workspace_budget_bytes"] == 300
    assert payload["training_kv_cost_objective"] == "p90"
    assert run.checkpoint_kv_compatibility(payload, args, planner)["status"] == "MATCH"
    other = SimpleNamespace(**vars(args))
    other.kv_mode, other.kv_plan_profile, other.kv_workspace_budget_bytes = "eager", None, None
    changed = run.checkpoint_kv_compatibility(payload, other)
    assert changed["status"] == "CHANGED_EXECUTION_CONFIGURATION"
    assert changed["changed_fields"] == ["kv_mode", "kv_planner"]
    assert run.checkpoint_kv_compatibility({}, other)["status"] == "LEGACY_CONFIGURATION_UNKNOWN"


def test_planned_smoke_training_reuses_bound_planner_and_updates_only_heads(
        planned_model, tmp_path, monkeypatch):
    args, model, prompt, revision, device, dtype = planned_model
    args.command, args.max_new_tokens = "smoke-train", 5
    args.checkpoint = str(tmp_path / "planned_head.pt")
    planner = run.bind_kv_planner(model, args)
    observed = []
    original = run.Qwen3ReferenceRouter

    def capture(*values, **options):
        observed.append(options.get("kv_planner"))
        return original(*values, **options)

    monkeypatch.setattr(run, "Qwen3ReferenceRouter", capture)
    result = run.smoke_train(model, prompt, revision, device, dtype, args)
    assert result["status"] == "PASS_STRUCTURAL_TRAINING_ONLY"
    assert result["frozen_backbone_unchanged"] and all(result["per_head_changed"])
    assert result["checkpoint_roundtrip_max_abs_logits"] == 0
    assert observed and all(value is planner for value in observed)


@pytest.mark.parametrize("mode", ["native", "eager", "lazy", "batched"])
def test_evaluation_passes_planner_only_to_batched_router(planned_model, monkeypatch, mode):
    args, model, prompt, _, device, _ = planned_model
    planner = run.bind_kv_planner(model, args)
    observed = []
    original = evaluate.Qwen3ReferenceRouter

    def capture(*values, **options):
        observed.append(options["kv_planner"])
        return original(*values, **options)

    monkeypatch.setattr(evaluate, "Qwen3ReferenceRouter", capture)
    tokenizer = SimpleNamespace(
        eos_token_id=None, apply_chat_template=lambda *a, **k: prompt.clone(),
        decode=lambda ids, **k: str(ids))
    evaluate.generate(model, tokenizer, "unused", "native" if mode == "native" else "every_other",
                      None, 3, args.tap, device, kv_mode="batched" if mode == "native" else mode,
                      kv_chunk_size=3, kv_planner=planner)
    assert observed == ([] if mode == "native" else [planner if mode == "batched" else None])


@pytest.mark.parametrize("option,value", [
    ("--kv-workspace-budget-bytes", "0"), ("--kv-plan-max-tokens", "0"),
    ("--kv-plan-max-tokens", "-1"), ("--kv-cost-objective", "median"),
])
def test_invalid_planner_options_rejected_by_both_parsers(option, value):
    for parser, required in ((run.make_parser(), ["verify"]),
                             (evaluate.make_parser(), ["--revision", "a" * 40,
                                                       "--checkpoint", "unused.pt"])):
        with pytest.raises(SystemExit):
            parser.parse_args(required + [option, value])


def test_profile_requires_batched_and_workspace_requires_profile():
    for options in (["--kv-plan-profile", "unused.json"],
                    ["--kv-workspace-budget-bytes", "100"]):
        args = run.make_parser().parse_args(["verify"] + options)
        with pytest.raises(ValueError, match="requires"):
            run.validate_kv_plan_args(args)
    args = run.make_parser().parse_args(["verify"])
    assert run.bind_kv_planner(object(), args) is None


@pytest.mark.parametrize("stage", ["smoke", "pilot"])
def test_pilot_propagates_planner_only_to_compatible_stages(tmp_path, monkeypatch, stage):
    out = tmp_path / stage
    profile_path = tmp_path / "profile.json"
    profile_path.write_text("{}")  # Subprocesses are mocked; this is not calibrated data.
    monkeypatch.setattr(sys, "argv", [
        "run_pilot.py", "--stage", stage, "--device", "cpu", "--run-dir", str(out),
        "--kv-mode", "batched", "--kv-chunk-size", "3", "--kv-plan-profile", str(profile_path),
        "--kv-plan-max-tokens", "16", "--kv-workspace-budget-bytes", "300",
        "--kv-cost-objective", "p90",
    ])
    monkeypatch.setattr(run_pilot.subprocess, "check_output",
                        lambda command, **unused: "a" * 40 if command[1] == "rev-parse" else "")
    monkeypatch.setattr(run_pilot.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    assert run_pilot.main() == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["kv_plan_profile"] == str(profile_path)
    assert manifest["kv_workspace_budget_bytes"] == 300
    for row in manifest["commands"]:
        command = row["command"]
        if row["name"] in {"pytest", "smoke_train_eager", "smoke_train_lazy"}:
            assert "--kv-plan-profile" not in command
        else:
            assert command[command.index("--kv-plan-profile") + 1] == str(profile_path)
            assert command[command.index("--kv-workspace-budget-bytes") + 1] == "300"
            assert command[command.index("--kv-plan-max-tokens") + 1] == "16"
            assert command[command.index("--kv-cost-objective") + 1] == "p90"
