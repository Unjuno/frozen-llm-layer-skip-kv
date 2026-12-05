"""Qwen3 v4.57.3 token-wise layer-mask reference executor.

This is a correctness-first, batch=1, eager-attention reference. It reuses the
EXISTING first-layer self-attention output through hooks. Each intermediate
layer has a linear head on [first_attention_tap, current_layer_input], called
immediately before that layer. The first block and final block stay active.
The former first-only, all-at-once head remains an explicit legacy baseline.

KV semantics: Eager means project K/V even when the block is bypassed.
Lazy means store its true input and reconstruct missing K/V BEFORE the next
execution of that layer, using the SAME frozen K-projection, K norm, RoPE,
V-projection and positions. mode='lazy' retains the per-position numerical
reference. mode='batched' pools pending positions, projects bounded chunks,
and appends the completed prefix once. Floating-point results can differ
between these modes; numerical gates must record the actual execution mode.
CPU synchronizations are deliberately present:
this reference is NOT a production GPU-fast serving implementation.

Source contract: transformers==4.57.3 Qwen3DecoderLayer/Attention.
Historical first-only pilot results do not validate the layerwise policy.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from transformers import DynamicCache

LAYERWISE_ROUTING_MODES = (
    "layerwise", "layerwise_current_only", "layerwise_shared_only", "layerwise_constant",
)
ROUTING_MODES = (*LAYERWISE_ROUTING_MODES, "early_global")
HEAD_ARCHITECTURES = {
    "layerwise": "layerwise_pre_state_v1",
    "layerwise_current_only": "layerwise_current_only_v1",
    "layerwise_shared_only": "layerwise_shared_only_v1",
    "layerwise_constant": "layerwise_constant_v1",
    "early_global": "early_global_v1",
}
INPUT_FEATURES = {
    "layerwise": "first_attention_tap + current_pre_layer_hidden",
    "layerwise_current_only": "zero + current_pre_layer_hidden",
    "layerwise_shared_only": "first_attention_tap + zero",
    "layerwise_constant": "zero + zero (learned per-layer bias)",
    "early_global": "first_attention_tap_only",
}
KV_MODES = ("eager", "lazy", "batched")


def _bernoulli_action(logits, exploration, deterministic):
    if not 0.0 <= exploration < 0.5:
        raise ValueError("exploration must be in [0,0.5)")
    probs = torch.sigmoid(logits)
    probs = exploration + (1.0 - 2.0 * exploration) * probs
    dist = torch.distributions.Bernoulli(probs=probs)
    sample = (probs >= 0.5).to(probs.dtype) if deterministic else dist.sample()
    return sample[0].to(dtype=torch.bool), dist.log_prob(sample).sum()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class LinearMaskHead(nn.Module):
    """Legacy first-only, all-at-once baseline; not the corrected policy."""

    routing = "early_global"
    architecture = "early_global_v1"

    def __init__(self, hidden_size: int, num_hidden_layers: int):
        super().__init__()
        if num_hidden_layers < 3:
            raise ValueError("Requires first, intermediate, and last decoder layers")
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.linear = nn.Linear(hidden_size, num_hidden_layers - 2, bias=True)

    def act(self, tap: torch.Tensor, exploration: float = 0.0, deterministic: bool = False):
        # Called inside torch.enable_grad to retain gradients only for head.
        logits = self.linear(tap.detach().to(dtype=self.linear.weight.dtype))
        return _bernoulli_action(logits, exploration, deterministic)


class LayerwiseLinearMaskHead(nn.Module):
    """One affine decision per intermediate layer, using two actual activations.

    layer_index is zero-based among intermediate layers (decoder index minus
    one). Concatenation preserves both inputs: it is equivalent to separate
    early/current linear projections plus a bias. No additional Attention,
    feature MLP, or learned representation transform is introduced.
    """

    routing = "layerwise"
    architecture = "layerwise_pre_state_v1"

    def __init__(self, hidden_size: int, num_hidden_layers: int, routing="layerwise"):
        super().__init__()
        if routing not in LAYERWISE_ROUTING_MODES:
            raise ValueError(f"Unknown layerwise routing: {routing}")
        self.routing = routing
        self.architecture = HEAD_ARCHITECTURES[routing]
        if hidden_size < 1 or num_hidden_layers < 3:
            raise ValueError("Requires positive hidden size and at least three layers")
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.heads = nn.ModuleList(
            nn.Linear(2 * hidden_size, 1, bias=True)
            for _ in range(num_hidden_layers - 2))

    def layer_logits(self, layer_index: int, first_tap: torch.Tensor,
                     current_state: torch.Tensor):
        if not 0 <= layer_index < len(self.heads):
            raise ValueError("Intermediate layer index is out of range")
        if (first_tap.ndim != 2 or current_state.shape != first_tap.shape
                or first_tap.shape[-1] != self.hidden_size):
            raise ValueError("Both activation inputs must have shape [batch, hidden_size]")
        linear = self.heads[layer_index]
        # Preserve the shape and dispatcher for all input ablations. Inactive
        # columns have zero input and zero gradient; the constant control learns
        # only a bias, not a token-dependent state. No backbone gradients.
        shared, current = first_tap.detach(), current_state.detach()
        if self.routing in ("layerwise_current_only", "layerwise_constant"):
            shared = torch.zeros_like(shared)
        if self.routing in ("layerwise_shared_only", "layerwise_constant"):
            current = torch.zeros_like(current)
        features = torch.cat((shared, current), dim=-1)
        return linear(features.to(dtype=linear.weight.dtype)).squeeze(-1)

    def act_layer(self, layer_index: int, first_tap: torch.Tensor,
                  current_state: torch.Tensor, exploration: float = 0.0,
                  deterministic: bool = False):
        if first_tap.shape[0] != 1:
            raise ValueError("Reference policy sampling supports batch=1 only")
        logits = self.layer_logits(layer_index, first_tap, current_state)
        return _bernoulli_action(logits, exploration, deterministic)


def make_mask_head(hidden_size: int, num_hidden_layers: int, routing="layerwise"):
    if routing in LAYERWISE_ROUTING_MODES:
        return LayerwiseLinearMaskHead(hidden_size, num_hidden_layers, routing=routing)
    if routing == "early_global":
        return LinearMaskHead(hidden_size, num_hidden_layers)
    raise ValueError(f"Unknown routing mode: {routing}")


def initialize_mask_head(head: nn.Module, initial_on: float):
    """Equal initial Bernoulli probability, before optional exploration."""
    import math
    if not 0.0 < initial_on < 1.0:
        raise ValueError("initial_on must be in (0,1)")
    with torch.no_grad():
        for module in head.modules():
            if isinstance(module, nn.Linear):
                module.weight.zero_()
                module.bias.fill_(math.log(initial_on / (1.0 - initial_on)))


@dataclass
class Pending:
    hidden: torch.Tensor
    position_ids: torch.Tensor
    cache_pos: torch.Tensor


class Qwen3ReferenceRouter:
    """Context manager patching only decoder-layer forward methods.

    One invocation processes one request (batch=1, decode length=1).
    Prefill is native and unconditional. A new DynamicCache is required for
    every replay. No torch.compile, sliding caches, beam search, or padding.
    """

    def __init__(self, model: nn.Module, head: Optional[nn.Module] = None,
                 mode: str = "eager", tap: str = "post_residual",
                 exploration: float = 0.05, deterministic: bool = False,
                 routing: Optional[str] = None, kv_chunk_size: int = 128,
                 kv_planner=None):
        if mode not in KV_MODES:
            raise ValueError("mode must be eager, lazy, or batched")
        if isinstance(kv_chunk_size, bool) or not isinstance(kv_chunk_size, int) or kv_chunk_size < 1:
            raise ValueError("kv_chunk_size must be a positive integer")
        if tap not in {"pre_residual", "post_residual"}:
            raise ValueError("tap must be pre_residual or post_residual")
        self.model = model
        self.head = head
        self.mode = mode
        # Bounds a projection's temporary working set, not total pending memory.
        self.kv_chunk_size = kv_chunk_size
        self.kv_planner = kv_planner
        if kv_planner is not None:
            if mode != "batched":
                raise ValueError("a K/V planner requires mode='batched'")
            if kv_planner.max_chunk_size > kv_chunk_size:
                raise ValueError("planner maximum chunk size exceeds the runtime chunk cap")
            kv_planner.assert_bound(model)
        self.tap = tap
        self.exploration = exploration
        self.deterministic = deterministic
        self.routing = routing or (head.routing if head is not None else "layerwise")
        if self.routing not in ROUTING_MODES:
            raise ValueError(f"Unknown routing mode: {self.routing}")
        if head is not None and head.routing != self.routing:
            raise ValueError("Head architecture does not match requested routing mode")
        self.layers = model.model.layers
        self.n_middle = len(self.layers) - 2
        if self.n_middle <= 0:
            raise ValueError("No intermediate layers")
        if head is not None and (head.hidden_size != model.config.hidden_size
                                 or head.num_hidden_layers != len(self.layers)):
            raise ValueError("Head dimensions do not match the backbone")
        if getattr(model.config, "_attn_implementation", None) != "eager":
            raise ValueError("Use attn_implementation='eager' for reference correctness")
        if any(t != "full_attention" for t in getattr(model.config, "layer_types",
                                                      ["full_attention"] * len(self.layers))):
            raise ValueError("This reference does not support sliding-window layers")
        if mode != "eager" and getattr(model.model.rotary_emb, "rope_type", "default") != "default":
            raise ValueError("Deferred KV requires fixed default RoPE; scaled/dynamic RoPE is not validated")
        self.active = False
        self.current_mask = None
        self.current_log_prob = None
        self.current_tap = None
        self._layer_log_probs = []
        self._visited_middle = 0
        self.forced_mask = None
        self.pending = {j: [] for j in range(1, len(self.layers) - 1)}
        self._shared_source = None
        self._shared_pending = None
        self._pending_refs = {}
        self._pending_hidden_bytes = 0
        self.stats = Counter()
        self._planned_chunk_histogram = Counter()
        self.masks = []
        self.log_probs = []
        self._orig = []
        self._hooks = []
        self._entered = False

    def __enter__(self):
        if self._entered:
            raise RuntimeError("Router context is already active")
        self._entered = True

        def capture_tap(tensor):
            if self.current_tap is not None:
                raise RuntimeError("First Attention tap was read more than once")
            if tensor.shape[:2] != (1, 1):
                raise ValueError("Only batch=1, one decode token is supported")
            self.current_tap = tensor[:, -1, :].detach()
            self.stats["tap_reads"] += 1
            if self.routing in LAYERWISE_ROUTING_MODES:
                # Do not choose future decisions from an incomplete state.
                return
            if self.forced_mask is None:
                if self.head is None:
                    raise ValueError("No head is available for policy sampling")
                if self.deterministic:
                    with torch.no_grad():
                        action, _ = self.head.act(self.current_tap, 0.0, deterministic=True)
                    self.current_log_prob = None
                else:
                    with torch.enable_grad():
                        action, lp = self.head.act(self.current_tap, self.exploration)
                    self.current_log_prob = lp
                # Correctness-first dispatch; CPU synchronization is not a speed technique.
                self.current_mask = [bool(v) for v in action.tolist()]
                self.stats["head_policy_calls"] += 1
            else:
                self.current_mask = self.forced_mask.copy()
                if self.head is not None:
                    with torch.no_grad():
                        _ = self.head.linear(self.current_tap.float())
                    self.stats["head_probe_calls"] += 1

        def on_attention_exit(module, args, output):
            if not self.active:
                return
            self.stats["first_attention_calls"] += 1
            if self.tap == "pre_residual":
                capture_tap(output[0] if isinstance(output, tuple) else output)

        def on_post_attention_norm_enter(module, args):
            # This is the actual residual-added tensor produced by the native
            # first decoder layer. No duplicate addition or Attention call.
            if self.active and self.tap == "post_residual":
                capture_tap(args[0])

        self._hooks.append(self.layers[0].self_attn.register_forward_hook(on_attention_exit))
        self._hooks.append(self.layers[0].post_attention_layernorm.register_forward_pre_hook(
            on_post_attention_norm_enter))
        for idx in range(1, len(self.layers) - 1):
            layer = self.layers[idx]
            original = layer.forward
            self._orig.append((layer, original))

            def routed(hidden_states, *args, _idx=idx, _orig=original, **kwargs):
                if not self.active:
                    return _orig(hidden_states, *args, **kwargs)
                if self.current_tap is None:
                    raise RuntimeError("First Attention must provide the shared activation")
                middle_index = _idx - 1
                if middle_index != self._visited_middle:
                    raise RuntimeError("Intermediate layers must be visited once in order")
                if self.routing in LAYERWISE_ROUTING_MODES:
                    self._select_layer(middle_index, hidden_states)
                self._visited_middle += 1
                cache = kwargs.get("past_key_values")
                cp = kwargs.get("cache_position")
                if not isinstance(cache, DynamicCache) or cp is None or cp.numel() != 1:
                    raise ValueError("Requires DynamicCache and 1-token decoding")
                if self.current_mask[_idx - 1]:
                    # A computed block ends the exact-identity sharing segment.
                    self._shared_source = self._shared_pending = None
                    self._materialize(_idx, cache)
                    actual = cache.layers[_idx].get_seq_length()
                    expected = int(cp[0].item())
                    if actual != expected:
                        raise RuntimeError(f"Layer {_idx} KV length {actual} != {expected}")
                    self.stats["executed_middle"] += 1
                    return _orig(hidden_states, *args, **kwargs)
                self.stats["skipped_middle"] += 1
                if self.mode == "eager":
                    self._project_and_append(_idx, hidden_states, kwargs["position_ids"],
                                             cp, kwargs["position_embeddings"], cache)
                    self.stats["eager_skip_projections"] += int(cp.numel())
                else:
                    self._defer(_idx, hidden_states, kwargs["position_ids"], cp)
                return hidden_states  # EXACT identity bypass, no attention or MLP
            layer.forward = routed
        return self

    def __exit__(self, exc_type, exc, tb):
        self.active = False
        self._shared_source = self._shared_pending = None
        for layer, original in self._orig:
            layer.forward = original
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        self._orig.clear()
        self._entered = False

    def _select_layer(self, middle_index, hidden_states):
        """Use the actual input produced by the preceding executed/skipped path."""
        if hidden_states.shape[:2] != (1, 1):
            raise ValueError("Only batch=1, one decode token is supported")
        current_state = hidden_states[:, -1, :].detach()
        if self.forced_mask is not None:
            action = self.forced_mask[middle_index]
            if self.head is not None:
                with torch.no_grad():
                    self.head.layer_logits(middle_index, self.current_tap, current_state)
                self.stats["head_probe_calls"] += 1
        else:
            if self.head is None:
                raise ValueError("No head is available for layerwise policy sampling")
            if self.deterministic:
                with torch.no_grad():
                    action_tensor, _ = self.head.act_layer(
                        middle_index, self.current_tap, current_state,
                        0.0, deterministic=True)
            else:
                with torch.enable_grad():
                    action_tensor, lp = self.head.act_layer(
                        middle_index, self.current_tap, current_state, self.exploration)
                self._layer_log_probs.append(lp)
            action = bool(action_tensor.item())
            self.stats["head_policy_calls"] += 1
        self.current_mask[middle_index] = bool(action)
        self.stats["layerwise_decisions"] += 1

    def begin_decode(self, forced_mask=None):
        if self.active:
            raise RuntimeError("Previous decode step has not ended")
        if forced_mask is not None:
            if len(forced_mask) != self.n_middle:
                raise ValueError("Mask width differs from number of intermediate layers")
            if any(x not in (0, 1, False, True) for x in forced_mask):
                raise ValueError("Masks must contain binary decisions")
            forced_mask = [bool(x) for x in forced_mask]
        self.forced_mask = forced_mask
        self.active = True
        self.current_mask = [None] * self.n_middle if self.routing in LAYERWISE_ROUTING_MODES else None
        self.current_log_prob = None
        self.current_tap = None
        self._layer_log_probs = []
        self._visited_middle = 0
        self._shared_source = self._shared_pending = None

    def end_decode(self):
        if (self.current_mask is None or any(x is None for x in self.current_mask)
                or self._visited_middle != self.n_middle):
            raise RuntimeError("Decode step finished without visiting all intermediate layers")
        if self.stats["first_attention_calls"] != len(self.masks) + 1:
            raise RuntimeError("First Attention was not invoked exactly once per decode step")
        if self.stats["tap_reads"] != len(self.masks) + 1:
            raise RuntimeError("Expected exactly one shared activation read per decode step")
        if self._layer_log_probs:
            # end_decode is normally called under the backbone's no_grad scope.
            # Explicitly retain the graph for the joint trajectory score.
            with torch.enable_grad():
                self.current_log_prob = torch.stack(self._layer_log_probs).sum()
        self.masks.append(self.current_mask.copy())
        if self.current_log_prob is not None:
            self.log_probs.append(self.current_log_prob)
        self.active = False
        self._shared_source = self._shared_pending = None
        return self.current_mask

    def _defer(self, idx, hidden, position_ids, cache_pos):
        # Adjacent skipped blocks return the very same tensor. One private
        # immutable snapshot is sufficient for that token/identity segment;
        # each layer still uses its OWN norm and projection weights later.
        if self.mode == "batched" and self._shared_source is hidden:
            row = self._shared_pending
            self.stats["shared_pending_reuses"] += 1
        else:
            row = Pending(hidden.detach().clone(), position_ids.detach().clone(),
                          cache_pos.detach().clone())
            self.stats["pending_hidden_clones"] += 1
            self.stats["pending_hidden_cloned_bytes"] += hidden.numel() * hidden.element_size()
            if self.mode == "batched":
                self._shared_source, self._shared_pending = hidden, row
        self.pending[idx].append(row)
        key = id(row)
        if key not in self._pending_refs:
            self._pending_hidden_bytes += row.hidden.numel() * row.hidden.element_size()
        self._pending_refs[key] = self._pending_refs.get(key, 0) + 1
        self.stats["peak_pending_hidden_bytes"] = max(
            self.stats["peak_pending_hidden_bytes"], self._pending_hidden_bytes)
        self.stats["lazy_deferred_positions"] += 1

    def _release_pending(self, idx):
        for row in self.pending[idx]:
            key = id(row)
            self._pending_refs[key] -= 1
            if self._pending_refs[key] == 0:
                del self._pending_refs[key]
                self._pending_hidden_bytes -= row.hidden.numel() * row.hidden.element_size()
        self.pending[idx] = []

    def _project_kv(self, idx, hidden, embeddings):
        attn = self.layers[idx].self_attn
        normalized = self.layers[idx].input_layernorm(hidden)
        batch, seq, _ = normalized.shape
        shape = (batch, seq, -1, attn.head_dim)
        k = attn.k_norm(attn.k_proj(normalized).view(shape)).transpose(1, 2)
        v = attn.v_proj(normalized).view(shape).transpose(1, 2)
        cos, sin = embeddings
        k = (k * cos.unsqueeze(1)) + (rotate_half(k) * sin.unsqueeze(1))
        self.stats["kv_projected_positions"] += seq
        return k, v

    def _project_and_append(self, idx, hidden, position_ids, cache_pos, embeddings, cache):
        k, v = self._project_kv(idx, hidden, embeddings)
        cos, sin = embeddings
        cache.update(k, v, idx, {"cos": cos, "sin": sin, "cache_position": cache_pos})
        self.stats["manual_kv_cache_updates"] += 1

    def _materialize(self, idx, cache):
        rows = self.pending[idx]
        if not rows:
            return
        previous_length = cache.layers[idx].get_seq_length()
        if int(rows[0].cache_pos[0].item()) != previous_length:
            raise RuntimeError("Pending KV does not start at current cached prefix")
        cps = torch.cat([r.cache_pos for r in rows], dim=0)
        expected = torch.arange(previous_length, previous_length + len(rows), device=cps.device)
        if not torch.equal(cps, expected):
            raise RuntimeError("Deferred positions are not contiguous or ordered")
        if self.mode == "batched":
            self._materialize_batched(idx, rows, cps, cache)
        else:
            # Keep the old operation-shape-preserving reference unchanged.
            for row in rows:
                cos_sin = self.model.model.rotary_emb(row.hidden, row.position_ids)
                self._project_and_append(idx, row.hidden, row.position_ids,
                                         row.cache_pos, cos_sin, cache)
                self.stats["lazy_projection_calls"] += 1
                self.stats["deferred_cache_updates"] += 1
        self.stats["lazy_reconstructed_positions"] += len(rows)
        self.stats["lazy_materialization_calls"] += 1
        self._release_pending(idx)

    def _materialize_batched(self, idx, rows, cache_positions, cache):
        """Project bounded chunks and append once, never a growing output cat.

        DynamicCache's full-attention DynamicLayer consumes pre-rotated K/V;
        it does not need RoPE coefficients. The output buffers below contain
        the entire pending prefix, so this is NOT a total memory/backlog cap.
        """
        total = len(rows)
        if self.kv_planner is not None:
            plan = self.kv_planner.plan(idx, total)
            attn = self.layers[idx].self_attn
            shape = (rows[0].hidden.shape[0], attn.k_proj.out_features // attn.head_dim,
                     total, attn.head_dim)
            keys, values = rows[0].hidden.new_empty(shape), rows[0].hidden.new_empty(shape)
            start = 0
            for size in plan.chunks:
                self._project_pending_into(idx, rows[start:start + size], keys, values, start)
                self._planned_chunk_histogram[size] += 1
                start += size
            self.stats["planned_materializations"] += 1
            self.stats["planned_cost_ns_sum"] += plan.predicted_cost_ns
            # Allocation and one final append are common to all planned
            # partitions. Calibration measures the copy path even for one chunk.
            cache.update(keys, values, idx, {"cache_position": cache_positions})
            self.stats["manual_kv_cache_updates"] += 1
            self.stats["deferred_cache_updates"] += 1
            return
        keys = values = None
        for start in range(0, total, self.kv_chunk_size):
            chunk = rows[start:start + self.kv_chunk_size]
            size = len(chunk)
            k, v = self._project_pending_chunk(idx, chunk)
            if total == size:
                keys, values = k, v
            else:
                if keys is None:
                    shape = (*k.shape[:2], total, k.shape[-1])
                    keys, values = k.new_empty(shape), v.new_empty(shape)
                keys[:, :, start:start + size, :].copy_(k)
                values[:, :, start:start + size, :].copy_(v)
        cache.update(keys, values, idx, {"cache_position": cache_positions})
        self.stats["manual_kv_cache_updates"] += 1
        self.stats["deferred_cache_updates"] += 1

    def _project_pending_chunk(self, idx, chunk):
        """Shared by the actual flush and its hardware calibration."""
        size = len(chunk)
        if size == 1:
            hidden, positions = chunk[0].hidden, chunk[0].position_ids
        else:
            hidden = torch.cat([row.hidden for row in chunk], dim=1)
            positions = torch.cat([row.position_ids for row in chunk], dim=1)
        embeddings = self.model.model.rotary_emb(hidden, positions)
        k, v = self._project_kv(idx, hidden, embeddings)
        self.stats["lazy_projection_calls"] += 1
        self.stats["lazy_batched_projection_calls"] += 1
        self.stats["largest_projection_batch"] = max(self.stats["largest_projection_batch"], size)
        return k, v

    def _project_pending_into(self, idx, chunk, keys, values, start):
        k, v = self._project_pending_chunk(idx, chunk)
        stop = start + len(chunk)
        keys[:, :, start:stop, :].copy_(k)
        values[:, :, start:stop, :].copy_(v)

    def stats_dict(self):
        return {**dict(self.stats),
                "routing": self.routing,
                "kv_mode": self.mode,
                "head_architecture": self.head.architecture if self.head is not None else None,
                "lazy_reconstruction": {"eager": "not_applicable", "lazy": "per_position_reference",
                                        "batched": "batched_chunked"}[self.mode],
                "kv_chunk_size": self.kv_chunk_size,
                "kv_planner": self.kv_planner.metadata() if self.kv_planner is not None else None,
                "planned_chunk_histogram": dict(self._planned_chunk_histogram),
                "pending_hidden_bytes_at_end": self._pending_hidden_bytes,
                "pending_positions_at_end": sum(len(x) for x in self.pending.values()),
                "decode_steps": len(self.masks),
                "executed_masks": self.masks}
