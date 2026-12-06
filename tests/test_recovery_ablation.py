"""Reconstructed pre-GPU ablation and task-data gates."""
import json
import itertools
from pathlib import Path
import pytest
import torch
from experiments.qwen3.run import (
    head_checkpoint, load_head_checkpoint, load_model, make_parser, smoke_train, verify,
)
from frozen_skip.qwen3_reference import (
    LAYERWISE_ROUTING_MODES, HEAD_ARCHITECTURES, make_mask_head,
)
from frozen_skip.task_data import jsonl_bytes, numeric_answer, task_exact, check_task_rows, question_id


@pytest.mark.parametrize("routing", LAYERWISE_ROUTING_MODES)
def test_ablation_input_dependency_and_gradient(routing):
    head = make_mask_head(4, 4, routing=routing)
    assert head.architecture == HEAD_ARCHITECTURES[routing]
    with torch.no_grad():
        for layer in head.heads:
            layer.weight.fill_(1)
            layer.bias.zero_()
    shared = torch.ones(1, 4, requires_grad=True)
    current = torch.full((1, 4), 2.0, requires_grad=True)
    actual = head.layer_logits(0, shared, current)
    use_shared = routing in ("layerwise", "layerwise_shared_only")
    use_current = routing in ("layerwise", "layerwise_current_only")
    assert actual.item() == 4 * use_shared + 8 * use_current
    assert torch.equal(head.layer_logits(0, shared + 3, current) - actual,
                       torch.full_like(actual, 12 * use_shared))
    assert torch.equal(head.layer_logits(0, shared, current + 3) - actual,
                       torch.full_like(actual, 12 * use_current))
    actual.sum().backward()
    assert shared.grad is None and current.grad is None
    assert torch.equal(head.heads[0].weight.grad[0, :4], torch.full((4,), float(use_shared)))
    assert torch.equal(head.heads[0].weight.grad[0, 4:], torch.full((4,), 2.0 * use_current))
    assert head.heads[0].bias.grad.item() == 1


@pytest.mark.parametrize("routing,tap,kv_mode", itertools.product(
    LAYERWISE_ROUTING_MODES, ["pre_residual", "post_residual"], ["eager", "lazy", "batched"]))
def test_cpu_matrix(routing, tap, kv_mode, tmp_path):
    torch.set_num_threads(1)
    args = make_parser().parse_args([
        "verify", "--model", "synthetic", "--device", "cpu", "--dtype", "float32",
        "--routing", routing, "--tap", tap, "--kv-mode", kv_mode,
        "--kv-chunk-size", "2", "--decode-steps", "4", "--max-new-tokens", "5",
        "--output", str(tmp_path / "verify.json"),
    ])
    model, _, prompt, revision, device, dtype = load_model(args)
    verify(model, prompt, revision, device, dtype, args)
    report = json.loads(Path(args.output).read_text())
    assert report["status"] == "PASS"
    assert report["environment"]["head_architecture"] == HEAD_ARCHITECTURES[routing]
    # Cost-only synthetic test: no quality claim.
    args.command = "smoke-train"
    args.output = str(tmp_path / "train.json")
    args.checkpoint = str(tmp_path / "head.pt")
    result = smoke_train(model, prompt, revision, device, dtype, args)
    assert result["status"] == "PASS_STRUCTURAL_TRAINING_ONLY"
    assert result["frozen_backbone_unchanged"]
    assert all(result["per_head_changed"])
    assert result["checkpoint_roundtrip_max_abs_logits"] == 0
    payload = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    for different in LAYERWISE_ROUTING_MODES:
        if different != routing:
            with pytest.raises(ValueError, match="mismatch"):
                load_head_checkpoint(payload, model, args.model, revision, args.tap, different, device)


@pytest.mark.parametrize("text,valid", [
    ("reason\n#### 42", True), ("#### +42.0", True), ("#### 1,000", True),
    ("42", False), ("reason 42", False), ("#### 4,2", False), ("#### NaN", False),
    ("#### 42\nmore", False), ("#### 4 2", False), ("#### 42x", False),
])
def test_numeric_grammar(text, valid):
    assert (numeric_answer(text) is not None) == valid


def test_task_scoring_and_unicode():
    target = "work\n#### 42"
    assert task_exact("another derivation\n#### 42.00", target, "gsm8k")
    assert not task_exact("the answer is 42", target, "gsm8k")
    assert not task_exact("#### 41", target, "gsm8k")
    assert task_exact(" A  B ", "a b")
    payload = (json.dumps({"prompt":"a\u2028b", "answer":target,"task":"gsm8k"}, ensure_ascii=False)+"\n").encode()
    rows = jsonl_bytes(payload)
    check_task_rows(rows)
    assert len(rows) == 1
    assert question_id("Ａ  b") == question_id("a b")
    with pytest.raises(ValueError, match="Malformed"):
        check_task_rows([{"prompt":"q","answer":"42","task":"gsm8k"}])


def test_split_role_and_prefix_identity(monkeypatch):
    import hashlib
    import frozen_skip.task_data as td
    raw = b'{"prompt":"q","answer":"#### 1","task":"gsm8k"}\n{"prompt":"r","answer":"#### 2","task":"gsm8k"}\n'
    rows = jsonl_bytes(raw)
    check_task_rows(rows)
    sha = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(td, "GSM8K_SPLITS", {"train": (2, sha)})
    used, scope = td.dataset_scope(raw, rows, operation="train", limit=1)
    assert used == rows[:1] and scope["dataset_split"] == "train"
    assert scope["dataset_sha256"] == sha and scope["used_examples"] == 1
    assert scope["used_examples_sha256"] != sha
    with pytest.raises(ValueError, match="not allowed"):
        td.dataset_scope(raw, rows, operation="evaluate")
    with pytest.raises(ValueError, match="Unregistered"):
        td.dataset_scope(raw + b"\n", rows, operation="train")
    monkeypatch.setattr(td, "GSM8K_SPLITS", {"test": (2, sha)})
    for op in ("train", "evaluate"):
        with pytest.raises(ValueError, match="locked"):
            td.dataset_scope(raw, rows, operation=op)
    with pytest.raises(ValueError, match="limit"):
        td.dataset_scope(raw, rows, operation="train", limit=3)


def test_manifest_matches_code():
    from frozen_skip.task_data import GSM8K_SPLITS
    source = Path(__file__).resolve().parents[1] / "data/gsm8k_recovery/manifest.json"
    manifest = json.loads(source.read_text())
    assert manifest["test_model_evaluation"] is False
    assert {k: (v["count"], v["sha256"]) for k,v in manifest["sets"].items()} == GSM8K_SPLITS


@pytest.mark.parametrize("text, expected", [
    ("work\n$$\n\\boxed{#### 135}\n$$", "135"),
    ("work\n\\boxed{135}", "135"),
    ("work\n\\[\\boxed{-1,234.50}\\]", "-1234.50"),
    ("work\n**#### 42**", "42"),
    ("work\n#### **42**", "42"),
    ("work\nFinal answer: 42", "42"),
    ("work\n#### $42$", "42"),
    ("work\n$10 + $32 = #### 42", "42"),
    ("work\nanswer #### 42, then 43", None),
    ("work\n#### 42 #### 43", None),
    ("work\n#### \\boxed{42}", "42"),
    ("work\n42", None),
    ("work\nThe example is \\boxed{42}", None),
    ("work\n\\boxed{42 + 1}", None),
    ("work\n#### 42\nmore", None),
    ("work\n\\boxed{4,2}", None),
    ("work\nFinal answer: 42 or 43", None),
    ("work\n#### 42 x", None),
])
def test_explicit_generated_numeric_answer(text, expected):
    from decimal import Decimal
    from frozen_skip.task_data import generated_numeric_answer
    got = generated_numeric_answer(text)
    assert got == (Decimal(expected) if expected is not None else None)
    if expected is not None:
        assert task_exact(text, "#### " + expected, "gsm8k")
