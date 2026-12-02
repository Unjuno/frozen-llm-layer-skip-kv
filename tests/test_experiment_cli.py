"""Offline integration tests for the corrected routing experiment entrypoints."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from experiments.qwen3 import run as experiment_run
from experiments.qwen3.run import (
    head_checkpoint, load_head_checkpoint, load_model, make_parser, smoke_train,
    verify, write_head_checkpoint,
)
from experiments.qwen3.evaluate import generate
from frozen_skip.qwen3_reference import initialize_mask_head, make_mask_head


@pytest.fixture
def setup_model():
    torch.set_num_threads(1)
    args = make_parser().parse_args([
        "verify", "--model", "synthetic", "--device", "cpu", "--dtype", "float32",
        "--decode-steps", "4", "--max-new-tokens", "5",
    ])
    model, _, prompt, revision, device, dtype = load_model(args)
    return args, model, prompt, revision, device, dtype


def test_versioned_checkpoint_roundtrip_and_default_architecture(setup_model, tmp_path):
    args, model, _, revision, device, _ = setup_model
    assert args.routing == "layerwise"
    head = make_mask_head(model.config.hidden_size, len(model.model.layers))
    payload = head_checkpoint(head, model, args, revision)
    path = tmp_path / "head.pt"
    write_head_checkpoint(path, payload)
    loaded = load_head_checkpoint(
        torch.load(path, map_location="cpu", weights_only=True),
        model, args.model, revision, args.tap, args.routing, device)
    assert loaded.architecture == "layerwise_pre_state_v1"
    assert all(torch.equal(value, loaded.state_dict()[key])
               for key, value in head.state_dict().items())
    with pytest.raises(FileExistsError):
        write_head_checkpoint(path, payload)


@pytest.mark.parametrize("field,value", [
    ("head_architecture", "early_global_v1"),
    ("routing", "early_global"),
    ("hidden_size", 999),
    ("checkpoint_schema_version", 1),
    ("tap", "pre_residual"),
    ("model_revision", "different_revision"),
])
def test_incompatible_checkpoint_is_rejected(setup_model, field, value):
    args, model, _, revision, device, _ = setup_model
    head = make_mask_head(model.config.hidden_size, len(model.model.layers))
    payload = head_checkpoint(head, model, args, revision)
    payload[field] = value
    with pytest.raises(ValueError, match="mismatch"):
        load_head_checkpoint(payload, model, args.model, revision, args.tap,
                              args.routing, device)


def test_old_global_checkpoint_requires_explicit_baseline(setup_model):
    args, model, _, revision, device, _ = setup_model
    old_head = make_mask_head(model.config.hidden_size, len(model.model.layers),
                              routing="early_global")
    payload = head_checkpoint(old_head, model, args, revision)
    for key in ("head_architecture", "routing", "checkpoint_schema_version", "hidden_size"):
        del payload[key]
    with pytest.raises(ValueError, match="requires --routing early_global"):
        load_head_checkpoint(payload, model, args.model, revision, args.tap,
                              args.routing, device)
    loaded = load_head_checkpoint(payload, model, args.model, revision, args.tap,
                                  "early_global", device)
    assert loaded.routing == "early_global"
    assert all(torch.equal(value, loaded.state_dict()[key])
               for key, value in old_head.state_dict().items())


def test_partially_tagged_checkpoint_cannot_bypass_architecture_guard(setup_model):
    args, model, _, revision, device, _ = setup_model
    old_head = make_mask_head(model.config.hidden_size, len(model.model.layers),
                              routing="early_global")
    payload = head_checkpoint(old_head, model, args, revision)
    del payload["head_architecture"]
    with pytest.raises(ValueError, match="mismatch"):
        load_head_checkpoint(payload, model, args.model, revision, args.tap,
                              "early_global", device)


@pytest.mark.parametrize("kv_mode", ["eager", "lazy"])
def test_synthetic_autoregressive_rloo_updates_all_heads_only(setup_model, tmp_path, kv_mode):
    args, model, prompt, revision, device, dtype = setup_model
    args.command = "smoke-train"
    args.kv_mode = kv_mode
    args.checkpoint = str(tmp_path / "heads.pt")
    args.output = str(tmp_path / "training.json")
    result = smoke_train(model, prompt, revision, device, dtype, args)
    assert result["status"] == "PASS_STRUCTURAL_TRAINING_ONLY"
    assert result["updates"] == 2
    assert result["head_changed"]
    assert result["per_head_changed"] == [True] * (len(model.model.layers) - 2)
    assert result["frozen_backbone_unchanged"]
    assert result["checkpoint_roundtrip_max_abs_logits"] == 0
    assert result["checkpoint_roundtrip_masks_match"]
    assert result["environment"]["routing"] == "layerwise"
    assert result["environment"]["kv_mode"] == kv_mode
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    for update in result["records"]:
        for rollout in update["rollouts"]:
            assert len(rollout["mask"]) == args.max_new_tokens - 1
            assert all(len(row) == len(model.model.layers) - 2 for row in rollout["mask"])


def test_verify_exercises_actual_feature_conditioned_decisions(setup_model, tmp_path):
    args, model, prompt, revision, device, dtype = setup_model
    args.output = str(tmp_path / "verification.json")
    verify(model, prompt, revision, device, dtype, args)
    result = json.loads((tmp_path / "verification.json").read_text())
    assert result["status"] == "PASS"
    expected = args.decode_steps * (len(model.model.layers) - 2)
    assert result["native_vs_masked_all_on"]["head_probe_calls"] == expected
    policy = result["feature_selected_eager_vs_lazy"]
    assert policy["pass"] and policy["masks_match"]
    assert policy["head_policy_calls"] == expected
    assert len(policy["executed_masks"]) == args.decode_steps


@pytest.mark.parametrize("kv_mode", ["eager", "lazy"])
def test_evaluation_executes_every_layer_head_and_preserves_all_on(setup_model, kv_mode):
    args, model, prompt, _, device, _ = setup_model

    class TokenizerStub:
        eos_token_id = None

        def apply_chat_template(self, *unused_args, **unused_kwargs):
            return prompt.clone()

        def decode(self, ids, **unused_kwargs):
            return ",".join(map(str, ids))

    tokenizer = TokenizerStub()
    head = make_mask_head(model.config.hidden_size, len(model.model.layers))
    initialize_mask_head(head, 0.99)
    calls = [0] * len(head.heads)
    handles = []
    for index, layer in enumerate(head.heads):
        def record_call(module, inputs, output, index=index):
            calls[index] += 1
        handles.append(layer.register_forward_hook(record_call))
    try:
        native, _, _ = generate(model, tokenizer, "unused", "native", head,
                                 5, args.tap, device, kv_mode=kv_mode)
        learned, _, active_rate = generate(
            model, tokenizer, "unused", "learned", head, 5, args.tap, device,
            kv_mode=kv_mode)
    finally:
        for handle in handles:
            handle.remove()
    assert native == learned
    assert active_rate == 1.0
    assert calls == [4] * len(head.heads)


@pytest.mark.parametrize("offline", [True, False])
def test_real_loader_uses_one_pinned_snapshot_without_tokenizer_hub_lookup(
        monkeypatch, tmp_path, offline):
    """Exercise the >100k-vocab regex check without network or model weights."""
    import huggingface_hub
    import requests
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    revision = "a" * 40
    snapshot = tmp_path / revision
    backend = Tokenizer(models.WordLevel(
        {"[UNK]": 0, **{f"token{i}": i + 1 for i in range(100001)}}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]").save_pretrained(snapshot)
    (snapshot / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "transformers_version": "4.51.3"}))

    def reject_network(*args, **kwargs):
        raise AssertionError("Loading the resolved local snapshot must not query the Hub")

    monkeypatch.setattr(huggingface_hub, "model_info", reject_network)
    monkeypatch.setattr(requests.sessions.Session, "request", reject_network)
    monkeypatch.setattr(experiment_run, "is_offline_mode", lambda: offline)
    resolutions = []

    def resolve(**kwargs):
        resolutions.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(experiment_run, "snapshot_download", resolve)
    fake_model = torch.nn.Module()
    fake_model.config = SimpleNamespace(model_type="qwen3", _attn_implementation="eager")
    fake_model.model = SimpleNamespace(layers=[None] * 28)

    def load_local_model(source, **kwargs):
        assert source == str(snapshot)
        assert kwargs["local_files_only"] is True
        assert kwargs["trust_remote_code"] is False
        return fake_model

    monkeypatch.setattr(experiment_run.AutoModelForCausalLM, "from_pretrained", load_local_model)
    args = make_parser().parse_args([
        "verify", "--model", "Qwen/Qwen3-0.6B", "--revision", revision,
        "--device", "cpu", "--dtype", "float32"])
    model, tokenizer, _, resolved_revision, _, _ = load_model(args)
    assert model is fake_model
    assert tokenizer.vocab_size > 100000
    assert tokenizer.name_or_path == str(snapshot)
    assert resolved_revision == revision
    assert len(resolutions) == 1
    assert resolutions[0]["repo_id"] == args.model
    assert resolutions[0]["revision"] == revision
    assert resolutions[0]["local_files_only"] is offline
    assert "*.safetensors" in resolutions[0]["allow_patterns"]
