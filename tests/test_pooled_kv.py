"""Deferred batching preserves the actual skip path and its causal cache."""
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import DynamicCache
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from frozen_skip.qwen3_reference import Qwen3ReferenceRouter


@pytest.fixture
def model():
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    config = Qwen3Config(
        vocab_size=127, hidden_size=64, intermediate_size=128,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128, attention_dropout=0.0,
        layer_types=["full_attention"] * 6, bos_token_id=2, eos_token_id=1,
        pad_token_id=0)
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval()
    model.requires_grad_(False)
    return model


def replay(model, mode, masks, chunk_size=128):
    cache = DynamicCache(config=model.config)
    logits = []
    with torch.no_grad():
        model(input_ids=torch.tensor([[2, 4, 5]]), past_key_values=cache, use_cache=True)
        with Qwen3ReferenceRouter(model, mode=mode, kv_chunk_size=chunk_size) as router:
            for index, mask in enumerate(masks):
                router.begin_decode(mask)
                output = model(input_ids=torch.tensor([[6 + index]]),
                               past_key_values=cache, use_cache=True)
                router.end_decode()
                logits.append(output.logits[:, -1, :].clone())
    return torch.stack(logits), cache, router


@pytest.mark.parametrize("backlog", [2, 5, 8])
@pytest.mark.parametrize("chunk_size", [1, 3, 128])
def test_batched_bursts_preserve_logits_cache_and_unused_tail(model, backlog, chunk_size):
    middle = len(model.model.layers) - 2
    masks = ([[False] * middle] * backlog + [[True] * middle]) * 2
    masks += [[False] * middle] * 2
    eager, eager_cache, _ = replay(model, "eager", masks)
    lazy, _, reference = replay(model, "lazy", masks)
    pooled, cache, router = replay(model, "batched", masks, chunk_size)
    torch.testing.assert_close(pooled, eager, atol=2e-4, rtol=0)
    torch.testing.assert_close(lazy, eager, atol=0, rtol=0)
    for layer, reference_layer in zip(cache.layers, eager_cache.layers):
        length = layer.get_seq_length()
        torch.testing.assert_close(layer.keys, reference_layer.keys[:, :, :length],
                                   atol=2e-4, rtol=0)
        torch.testing.assert_close(layer.values, reference_layer.values[:, :, :length],
                                   atol=2e-4, rtol=0)
    stats, old = router.stats_dict(), reference.stats_dict()
    assert stats["pending_positions_at_end"] == 2 * middle
    assert stats["lazy_reconstructed_positions"] == 2 * backlog * middle
    assert stats["deferred_cache_updates"] == 2 * middle
    assert old["deferred_cache_updates"] == 2 * backlog * middle
    assert stats["lazy_projection_calls"] == 2 * middle * math.ceil(backlog / chunk_size)
    assert stats["largest_projection_batch"] <= chunk_size
    # Consecutive identity skips reuse a private snapshot, retaining all layers'
    # different projection weights. Savings include the unused tail inputs.
    assert stats["pending_hidden_clones"] * middle == old["pending_hidden_clones"]
    assert stats["pending_hidden_bytes_at_end"] * middle == old["pending_hidden_bytes_at_end"]
    assert stats["peak_pending_hidden_bytes"] * middle == old["peak_pending_hidden_bytes"]


def test_partial_resume_preserves_other_layers_shared_inputs(model):
    masks = [[False] * 4, [False] * 4, [True, False, True, False],
             [False, True, False, True], [True] * 4]
    eager, eager_cache, _ = replay(model, "eager", masks)
    pooled, cache, router = replay(model, "batched", masks, chunk_size=2)
    torch.testing.assert_close(pooled, eager, atol=2e-4, rtol=0)
    for layer, reference in zip(cache.layers, eager_cache.layers):
        torch.testing.assert_close(layer.keys, reference.keys, atol=2e-4, rtol=0)
        torch.testing.assert_close(layer.values, reference.values, atol=2e-4, rtol=0)
    assert not router._pending_refs
    assert router.stats_dict()["pending_hidden_bytes_at_end"] == 0
    assert router.stats_dict()["pending_positions_at_end"] == 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_saved_input_is_private_even_when_shared_across_layers(model):
    router = Qwen3ReferenceRouter(model, mode="batched")
    hidden = torch.randn(1, 1, model.config.hidden_size)
    original = hidden.clone()
    positions = torch.tensor([[3]])
    cache_position = torch.tensor([3])
    router._defer(1, hidden, positions, cache_position)
    router._defer(2, hidden, positions, cache_position)
    # A caller may change or reuse its tensors after deferral. Both consumers
    # must still see the original values; no source tensor is the saved state.
    hidden.fill_(99)
    positions.fill_(99)
    cache_position.fill_(99)
    for layer in (1, 2):
        saved = router.pending[layer][0]
        assert torch.equal(saved.hidden, original)
        assert saved.position_ids.item() == saved.cache_pos.item() == 3
    router._release_pending(1)
    assert router.stats_dict()["pending_hidden_bytes_at_end"] == original.numel() * original.element_size()
    router._release_pending(2)
    assert router.stats_dict()["pending_hidden_bytes_at_end"] == 0


def test_out_of_order_pool_rejected_before_cache_write(model):
    _, cache, router = replay(model, "batched", [[False] * 4] * 3)
    before = cache.layers[1].keys.clone()
    router.pending[1][1].cache_pos.add_(1)
    with pytest.raises(RuntimeError, match="contiguous or ordered"):
        router._materialize(1, cache)
    assert torch.equal(cache.layers[1].keys, before)
    assert len(router.pending[1]) == 3


def test_failed_batched_append_retains_inputs_for_retry(model, monkeypatch):
    _, cache, router = replay(model, "batched", [[False] * 4] * 3)
    before_bytes = router.stats_dict()["pending_hidden_bytes_at_end"]
    update = cache.update

    def reject(*args, **kwargs):
        raise RuntimeError("simulated cache write failure")

    monkeypatch.setattr(cache, "update", reject)
    with pytest.raises(RuntimeError, match="simulated cache write failure"):
        router._materialize(1, cache)
    assert len(router.pending[1]) == 3
    assert router.stats_dict()["pending_hidden_bytes_at_end"] == before_bytes
    monkeypatch.setattr(cache, "update", update)
    router._materialize(1, cache)
    assert cache.layers[1].get_seq_length() == 6
    assert len(router.pending[1]) == 0
    # Other layers still own the shared saved inputs.
    assert router.stats_dict()["pending_hidden_bytes_at_end"] == before_bytes


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_projection_chunk_size_rejected(model, size):
    with pytest.raises(ValueError, match="positive integer"):
        Qwen3ReferenceRouter(model, mode="batched", kv_chunk_size=size)


@pytest.mark.parametrize("mode", ["lazy", "batched"])
def test_deferred_modes_reject_unvalidated_dynamic_rope(model, mode):
    model.model.rotary_emb.rope_type = "dynamic"
    with pytest.raises(ValueError, match="fixed default RoPE"):
        Qwen3ReferenceRouter(model, mode=mode)
