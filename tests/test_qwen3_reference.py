"""CPU tests for a randomly initialized, small but *real* Qwen3 architecture.

Pretrained checkpoint integration, numerical BF16, and GPU performance need
their own later runs. This suite never downloads pretrained model weights.
"""
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import DynamicCache
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from frozen_skip.qwen3_reference import (
    LayerwiseLinearMaskHead, LinearMaskHead, Qwen3ReferenceRouter,
    initialize_mask_head, make_mask_head,
)
from experiments.qwen3.run import run_fixed, mask_cases


@pytest.fixture
def tiny():
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    config = Qwen3Config(
        vocab_size=127, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128, attention_dropout=0.0,
        layer_types=["full_attention"] * 4, bos_token_id=2, eos_token_id=1,
        pad_token_id=0)
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@pytest.mark.parametrize("tap", ["pre_residual", "post_residual"])
def test_all_on_does_not_change_native_logits_or_first_mlp(tiny, tap):
    prompt = torch.tensor([[2, 4, 5]], dtype=torch.long)
    tokens = [6, 7, 8, 9, 10]
    native, _ = run_fixed(tiny, prompt, tokens)
    masks = [[True] * (len(tiny.model.layers) - 2) for _ in tokens]
    outputs, stats = run_fixed(tiny, prompt, tokens, masks, head_probe=True, tap=tap)
    assert torch.allclose(native, outputs, atol=1e-5, rtol=0)
    assert stats["first_attention_calls"] == len(tokens)
    assert stats["head_probe_calls"] == len(tokens) * (len(tiny.model.layers) - 2)
    assert stats["tap_reads"] == len(tokens)
    # One prefill invocation + one first-layer MLP invocation per decode step.
    assert stats["first_block_mlp_invocations"] == len(tokens) + 1


@pytest.mark.parametrize("name", ["all_on", "all_off", "single_skip",
                                  "alternating", "off_then_resume", "random"])
def test_eager_vs_lazy_fixed_replay(tiny, name):
    prompt = torch.tensor([[2, 4, 5]], dtype=torch.long)
    # Include multiple skip/resume cycles and a longer pending-KV prefix.
    tokens = list(range(6, 30))
    masks = mask_cases(len(tiny.model.layers) - 2, len(tokens))[name]
    eager, es = run_fixed(tiny, prompt, tokens, masks, mode="eager")
    lazy, ls = run_fixed(tiny, prompt, tokens, masks, mode="lazy")
    assert torch.allclose(eager, lazy, atol=2e-4, rtol=0)
    expected_pending = sum(len(tokens) -
                           max([idx + 1 for idx, row in enumerate(masks) if row[j]] or [0])
                           for j in range(len(tiny.model.layers) - 2))
    assert ls["pending_positions_at_end"] == expected_pending
    assert es["first_attention_calls"] == len(tokens)


def test_cpu_fp32_lazy_resume_matches_eager_logits_and_cache_exactly(tiny):
    """Guard the reference's operation-shape-preserving KV reconstruction.

    Batched deferred projections previously introduced FP32 rounding differences
    that accumulated beyond the real-model verification gate. This known tiny
    CPU fixture detects that regression in actual logits and completed caches.
    """
    assert next(tiny.parameters()).dtype == torch.float32
    assert next(tiny.parameters()).device.type == "cpu"
    tokens = list(range(6, 15))
    masks = [[False, False], [False, True], [True, False],
             [False, False], [False, True], [True, False],
             [False, False], [False, False], [True, True]]

    def replay(mode):
        cache = DynamicCache(config=tiny.config)
        outputs = []
        with torch.no_grad():
            tiny(input_ids=torch.tensor([[2, 4, 5]]), past_key_values=cache,
                 use_cache=True)
            with Qwen3ReferenceRouter(tiny, mode=mode) as runner:
                for token, mask in zip(tokens, masks):
                    runner.begin_decode(mask)
                    output = tiny(input_ids=torch.tensor([[token]]),
                                  past_key_values=cache, use_cache=True)
                    runner.end_decode()
                    outputs.append(output.logits[:, -1, :].clone())
        return torch.stack(outputs), cache, runner.stats_dict()

    eager, eager_cache, _ = replay("eager")
    lazy, lazy_cache, stats = replay("lazy")
    assert stats["lazy_reconstructed_positions"] > 0
    assert stats["pending_positions_at_end"] == 0
    assert torch.equal(eager, lazy)
    for eager_layer, lazy_layer in zip(eager_cache.layers, lazy_cache.layers):
        assert eager_layer.get_seq_length() == lazy_layer.get_seq_length() == 3 + len(tokens)
        assert torch.equal(eager_layer.keys, lazy_layer.keys)
        assert torch.equal(eager_layer.values, lazy_layer.values)


def test_head_policy_gradients_do_not_touch_frozen_llm(tiny):
    torch.manual_seed(147)
    head = LayerwiseLinearMaskHead(tiny.config.hidden_size, len(tiny.model.layers))
    cache = DynamicCache(config=tiny.config)
    with torch.no_grad():
        tiny(input_ids=torch.tensor([[2, 4]]), past_key_values=cache, use_cache=True)
    with Qwen3ReferenceRouter(tiny, head=head, mode="eager") as runner:
        with torch.no_grad():
            for tok in (6, 7, 8):
                runner.begin_decode()
                tiny(input_ids=torch.tensor([[tok]]), past_key_values=cache, use_cache=True)
                runner.end_decode()
    assert len(runner.log_probs) == 3
    assert all(logp.requires_grad for logp in runner.log_probs)
    loss = -torch.stack(runner.log_probs).sum()
    loss.backward()
    width = tiny.config.hidden_size
    for layer_head in head.heads:
        grad = layer_head.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
        # Both first-Attention and current pre-layer features train every head.
        assert grad[:, :width].abs().sum() > 0
        assert grad[:, width:].abs().sum() > 0
        assert layer_head.bias.grad is not None
        assert torch.isfinite(layer_head.bias.grad).all()
    assert all(p.grad is None for p in tiny.parameters())


def test_mask_width_is_guarded(tiny):
    with Qwen3ReferenceRouter(tiny) as runner:
        with pytest.raises(ValueError):
            runner.begin_decode([True])


@pytest.mark.parametrize("tap", ["pre_residual", "post_residual"])
def test_tap_is_actual_native_activation(tiny, tap):
    """Read the native tensor; no extra residual or attention computation."""
    prompt = torch.tensor([[2, 4, 5]])
    cache = DynamicCache(config=tiny.config)
    with torch.no_grad():
        tiny(input_ids=prompt, past_key_values=cache, use_cache=True)
    seen = []
    block = tiny.model.layers[0]
    if tap == "pre_residual":
        handle = block.self_attn.register_forward_hook(
            lambda module, args, result: seen.append(result[0]))
    else:
        handle = block.post_attention_layernorm.register_forward_pre_hook(
            lambda module, args: seen.append(args[0]))
    try:
        with Qwen3ReferenceRouter(tiny, tap=tap) as runner, torch.no_grad():
            runner.begin_decode([True] * runner.n_middle)
            tiny(input_ids=torch.tensor([[6]]), past_key_values=cache, use_cache=True)
            runner.end_decode()
            assert len(seen) == 1
            assert runner.current_tap.data_ptr() == seen[0][:, -1, :].data_ptr()
            assert torch.equal(runner.current_tap, seen[0][:, -1, :])
    finally:
        handle.remove()


def test_project_only_matches_native_kv(tiny):
    """Independent native Attention cache vs manual projection on same input."""
    prompt = torch.tensor([[2, 4, 5]])
    a = DynamicCache(config=tiny.config)
    b = DynamicCache(config=tiny.config)
    with torch.no_grad():
        tiny(input_ids=prompt, past_key_values=a, use_cache=True)
        tiny(input_ids=prompt, past_key_values=b, use_cache=True)
        tiny(input_ids=torch.tensor([[6]]), past_key_values=a, use_cache=True)
        with Qwen3ReferenceRouter(tiny, mode="eager") as runner:
            runner.begin_decode([False] + [True] * (runner.n_middle - 1))
            tiny(input_ids=torch.tensor([[6]]), past_key_values=b, use_cache=True)
            runner.end_decode()
    # Layer index 1 receives the same native first-block output in both paths.
    # Compare its KV independently of downstream changes caused by skipping it.
    assert torch.allclose(a.layers[1].keys, b.layers[1].keys, atol=1e-6, rtol=0)
    assert torch.allclose(a.layers[1].values, b.layers[1].values, atol=1e-6, rtol=0)


def policy_replay(model, head, tokens, *, mode="eager", tap="post_residual",
                  deterministic=True):
    """Exercise an actual policy with a fresh native prefill and fixed tokens."""
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        model(input_ids=torch.tensor([[2, 4, 5]]), past_key_values=cache,
              use_cache=True)
    runner = Qwen3ReferenceRouter(model, head=head, mode=mode, tap=tap,
                                  deterministic=deterministic, exploration=0.0)
    outputs = []
    with runner, torch.no_grad():
        for token in tokens:
            runner.begin_decode()
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                        use_cache=True)
            runner.end_decode()
            outputs.append(out.logits[:, -1, :].clone())
    return torch.stack(outputs), runner


@pytest.mark.parametrize("source", ["first_attention", "current_layer_input"])
def test_each_feature_source_can_change_a_layer_decision(source):
    """The two input signals remain separately observable to the affine head."""
    head = LayerwiseLinearMaskHead(4, 4)
    initialize_mask_head(head, 0.5)
    feature_index = 0 if source == "first_attention" else 4
    with torch.no_grad():
        head.heads[1].weight[0, feature_index] = 2.0
    early = torch.zeros(1, 4)
    current = torch.zeros(1, 4)
    varied = early if source == "first_attention" else current
    varied[0, 0] = -1.0
    off, _ = head.act_layer(1, early, current, deterministic=True)
    varied[0, 0] = 1.0
    on, _ = head.act_layer(1, early, current, deterministic=True)
    assert off.ndim == on.ndim == 0
    assert not bool(off) and bool(on)


def test_head_features_are_detached_from_the_frozen_computation():
    head = LayerwiseLinearMaskHead(4, 3)
    early = torch.randn(1, 4, requires_grad=True)
    current = torch.randn(1, 4, requires_grad=True)
    _, logp = head.act_layer(0, early, current)
    (-logp).backward()
    assert early.grad is None and current.grad is None
    assert head.heads[0].weight.grad is not None
    assert torch.isfinite(head.heads[0].weight.grad).all()


@pytest.mark.parametrize("tap", ["pre_residual", "post_residual"])
def test_upstream_decision_changes_later_decision_with_first_tap_fixed(tiny, tap):
    """A causal branch change must reach a later head in the same token.

    A native pass supplies independent pre-layer reference states. The first
    intermediate head then toggles between bypass and execution. The second
    head separates those two actual states while its first-tap weights are
    zero. A first-only/all-at-once implementation cannot satisfy this test.
    """
    cache = DynamicCache(config=tiny.config)
    with torch.no_grad():
        tiny(input_ids=torch.tensor([[2, 4, 5]]), past_key_values=cache,
             use_cache=True)
    reference = {}
    handles = []
    for idx in (1, 2):
        def capture(module, args, idx=idx):
            reference[idx] = args[0][:, -1, :].detach().clone()
        handles.append(tiny.model.layers[idx].register_forward_pre_hook(capture))
    try:
        with torch.no_grad():
            tiny(input_ids=torch.tensor([[6]]), past_key_values=cache,
                 use_cache=True)
    finally:
        for handle in handles:
            handle.remove()

    bypass_state, executed_state = reference[1], reference[2]
    delta = executed_state - bypass_state
    assert delta.square().sum() > 1e-8
    # Set a margin of approximately +/-1 on the two reference states.
    separating_weight = 2.0 * delta / delta.square().sum()
    midpoint = (executed_state + bypass_state) / 2.0

    class RecordingHead(LayerwiseLinearMaskHead):
        def __init__(self, *args):
            super().__init__(*args)
            self.observed = []

        def act_layer(self, layer_index, first_tap, current_state,
                      exploration=0.0, deterministic=False):
            self.observed.append((layer_index, first_tap.clone(), current_state.clone()))
            return super().act_layer(layer_index, first_tap, current_state,
                                    exploration, deterministic=deterministic)

    head = RecordingHead(tiny.config.hidden_size, len(tiny.model.layers))
    initialize_mask_head(head, 0.5)
    with torch.no_grad():
        head.heads[1].weight[0, tiny.config.hidden_size:] = separating_weight[0]
        head.heads[1].bias[0] = -(separating_weight * midpoint).sum()

    traces, masks = [], []
    for first_decision in (False, True):
        head.observed.clear()
        with torch.no_grad():
            head.heads[0].bias.fill_(20.0 if first_decision else -20.0)
        _, runner = policy_replay(tiny, head, [6], tap=tap)
        traces.append(list(head.observed))
        masks.append(runner.masks[0])
    assert masks == [[False, False], [True, True]]
    assert [entry[0] for entry in traces[0]] == [0, 1]
    assert [entry[0] for entry in traces[1]] == [0, 1]
    # Same early information in both branches, including at the later head.
    for layer_index in (0, 1):
        assert torch.equal(traces[0][layer_index][1], traces[1][layer_index][1])
    assert torch.equal(traces[0][1][2], bypass_state)
    assert torch.equal(traces[1][1][2], executed_state)


@pytest.mark.parametrize("tap", ["pre_residual", "post_residual"])
@pytest.mark.parametrize("decisions", [(False, True), (True, False)])
def test_layer_heads_run_before_their_own_block_and_skip_actual_work(tiny, tap, decisions):
    """Trace real submodules; a skipped block runs neither Attention nor MLP."""
    head = LayerwiseLinearMaskHead(tiny.config.hidden_size, len(tiny.model.layers))
    initialize_mask_head(head, 0.5)
    with torch.no_grad():
        for layer_head, on in zip(head.heads, decisions):
            layer_head.bias.fill_(20.0 if on else -20.0)
    cache = DynamicCache(config=tiny.config)
    with torch.no_grad():
        tiny(input_ids=torch.tensor([[2, 4, 5]]), past_key_values=cache,
             use_cache=True)
    events, handles = [], []

    def record(label):
        def hook(module, args):
            events.append(label)
        return hook

    for index, block in enumerate(tiny.model.layers):
        handles.append(block.self_attn.register_forward_pre_hook(record(f"attention_{index}")))
        handles.append(block.mlp.register_forward_pre_hook(record(f"mlp_{index}")))
    for index, layer_head in enumerate(head.heads):
        handles.append(layer_head.register_forward_pre_hook(record(f"head_{index + 1}")))
    try:
        with Qwen3ReferenceRouter(tiny, head=head, tap=tap,
                                  deterministic=True) as runner, torch.no_grad():
            runner.begin_decode()
            tiny(input_ids=torch.tensor([[6]]), past_key_values=cache,
                 use_cache=True)
            runner.end_decode()
    finally:
        for handle in handles:
            handle.remove()
    expected = ["attention_0", "mlp_0"]
    for index, on in enumerate(decisions, start=1):
        expected.append(f"head_{index}")
        if on:
            expected += [f"attention_{index}", f"mlp_{index}"]
    expected += ["attention_3", "mlp_3"]
    assert events == expected
    assert runner.masks == [list(decisions)]
    assert runner.stats["first_attention_calls"] == 1
    assert runner.stats["head_policy_calls"] == len(decisions)


@pytest.mark.parametrize("tap", ["pre_residual", "post_residual"])
def test_actual_layerwise_policy_agrees_under_eager_and_lazy_kv(tiny, tap):
    """No forced masks: same causal policy produces the same paths and logits."""
    head = LayerwiseLinearMaskHead(tiny.config.hidden_size, len(tiny.model.layers))
    initialize_mask_head(head, 0.5)
    with torch.no_grad():
        for index, linear in enumerate(head.heads):
            linear.weight[0, index] = 2.0
            linear.weight[0, tiny.config.hidden_size + index] = 10.0
    tokens = list(range(6, 30))
    eager, er = policy_replay(tiny, head, tokens, mode="eager", tap=tap)
    lazy, lr = policy_replay(tiny, head, tokens, mode="lazy", tap=tap)
    assert er.masks == lr.masks
    assert torch.allclose(eager, lazy, atol=2e-4, rtol=0)
    assert lr.stats["lazy_reconstructed_positions"] > 0
    assert er.stats["skipped_middle"] > 0
    assert er.stats["executed_middle"] > 0
    assert er.stats["head_policy_calls"] == len(tokens) * len(head.heads)


def test_legacy_global_router_remains_an_explicit_baseline(tiny):
    assert isinstance(make_mask_head(64, 4), LayerwiseLinearMaskHead)
    head = make_mask_head(64, 4, routing="early_global")
    assert isinstance(head, LinearMaskHead)
    initialize_mask_head(head, 0.75)
    tokens = [6, 7, 8]
    _, runner = policy_replay(tiny, head, tokens)
    assert runner.routing == "early_global"
    assert runner.masks == [[True, True]] * len(tokens)
    assert runner.stats["head_policy_calls"] == len(tokens)


@pytest.mark.parametrize("routing", ["layerwise", "early_global"])
def test_explicit_routing_must_match_head_architecture(tiny, routing):
    opposite = "early_global" if routing == "layerwise" else "layerwise"
    head = make_mask_head(64, 4, routing=opposite)
    with pytest.raises(ValueError, match="architecture"):
        Qwen3ReferenceRouter(tiny, head=head, routing=routing)
