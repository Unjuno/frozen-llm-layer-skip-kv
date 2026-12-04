"""Independent finite enumeration, certificate faults, and actual cache replay."""
from copy import deepcopy
import random
import types

import pytest

from frozen_skip.kv_planner import (
    BoundKVPlanner, Choice, ChunkPlanner, KERNEL_CONTRACT, PROFILE_SCHEMA,
    check_certificate, runtime_signature,
)


def enumerate_partitions(total, choices):
    if total == 0:
        yield ()
    for size in choices:
        if size <= total:
            for tail in enumerate_partitions(total - size, choices):
                yield (size,) + tail


def test_plans_match_exhaustive_compositions_with_nonmonotone_costs():
    rng = random.Random(20261205)
    for _ in range(30):
        choices = [Choice(size, rng.randrange(0, 100), size * 17)
                   for size in range(1, 6)]
        budget = rng.randrange(1, 6) * 17
        planner = ChunkPlanner(choices, budget_bytes=budget, max_tokens=9)
        costs = {c.size: c.cost_ns for c in choices if c.scratch_bytes <= budget}
        for total in range(10):
            oracle = min(sum(costs[n] for n in p)
                         for p in enumerate_partitions(total, costs))
            plan = planner.plan(total)
            assert sum(plan.chunks) == total
            assert plan.predicted_cost_ns == oracle
            assert check_certificate(planner.certificate(total))


def test_greedy_largest_chunk_is_not_assumed_optimal():
    planner = ChunkPlanner([Choice(1, 10, 1), Choice(2, 11, 2), Choice(3, 30, 3)],
                           budget_bytes=3, max_tokens=4)
    assert planner.plan(4).chunks == (2, 2)
    assert planner.plan(4).predicted_cost_ns == 22
    assert planner.plan(0).chunks == ()
    with pytest.raises(ValueError, match="horizon"):
        planner.plan(5)


@pytest.mark.parametrize("choices,budget", [
    ([Choice(2, 1, 1)], 5),
    ([Choice(1, 1, 2)], 1),
    ([Choice(1, 1, 1), Choice(1, 2, 1)], 5),
])
def test_infeasible_and_duplicate_profiles_are_rejected(choices, budget):
    with pytest.raises(ValueError):
        ChunkPlanner(choices, budget_bytes=budget, max_tokens=8)


@pytest.mark.parametrize("field,value", [("size", 0), ("size", True),
                                         ("cost_ns", -1), ("cost_ns", 1.2),
                                         ("scratch_bytes", -1)])
def test_cost_domain_is_exact_nonnegative_integer(field, value):
    args = dict(size=1, cost_ns=1, scratch_bytes=1)
    args[field] = value
    with pytest.raises(ValueError):
        Choice(**args)


def test_certificate_rejects_suboptimal_but_feasible_witness_and_missing_rows():
    planner = ChunkPlanner([Choice(1, 10, 1), Choice(2, 11, 2), Choice(3, 30, 3)],
                           budget_bytes=3, max_tokens=4)
    certificate = planner.certificate(4)
    for mutate in (
        lambda c: c.update(chunks=[3, 1]),
        lambda c: c.update(chunks=[2]),
        lambda c: c["dp_cost_ns"].__setitem__(4, 40),
        lambda c: c.update(budget_bytes=1),
    ):
        bad = deepcopy(certificate)
        mutate(bad)
        with pytest.raises(ValueError):
            check_certificate(bad)


@pytest.fixture
def model():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from experiments.qwen3.run import load_model
    torch.set_num_threads(1)
    args = types.SimpleNamespace(model="synthetic", device="cpu", dtype="float32",
                                 seed=1234)
    return load_model(args)[0]


def profile_for(model):
    return {
        "schema_version": PROFILE_SCHEMA, "kernel_contract": KERNEL_CONTRACT,
        "runtime": runtime_signature(model),
        "layers": [
            {"layer_index": idx, "choices": [
                {"size": size, "mean_ns": cost, "p90_ns": cost + 1,
                 "scratch_bytes": size * 100, "numerical_pass": True}
                for size, cost in ((1, 10), (2, 11), (3, 30))]}
            for idx in range(1, len(model.model.layers) - 1)],
    }


def test_binding_rejects_stale_hardware_numerics_and_nonfrozen_weights(model):
    profile = profile_for(model)
    broken = deepcopy(profile)
    broken["runtime"]["dtype"] = "torch.bfloat16"
    with pytest.raises(ValueError, match="runtime mismatch: dtype"):
        BoundKVPlanner(broken, model)
    broken = deepcopy(profile)
    broken["layers"][0]["choices"][0]["numerical_pass"] = False
    with pytest.raises(ValueError, match="size-one"):
        BoundKVPlanner(broken, model)
    with pytest.raises(ValueError, match="size-one"):
        BoundKVPlanner(profile, model, budget_bytes=99)
    planner = BoundKVPlanner(profile, model)
    model.train()
    with pytest.raises(ValueError, match="evaluation"):
        planner.assert_bound(model)
    model.eval()
    next(model.parameters()).requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        planner.assert_bound(model)


def test_budget_cap_numeric_gate_and_p90_change_only_admitted_choices(model):
    profile = profile_for(model)
    profile["layers"][0]["choices"][2]["numerical_pass"] = False
    planner = BoundKVPlanner(profile, model, budget_bytes=200,
                             max_chunk_size=2, objective="p90")
    assert planner.plan(1, 4).chunks == (2, 2)
    assert planner.plan(1, 4).predicted_cost_ns == 24
    assert planner.metadata()["budgets_bytes"]["1"] == 200


def test_planned_nonuniform_chunks_preserve_real_cache_order_and_logits(model):
    import torch
    from transformers import DynamicCache
    from frozen_skip.qwen3_reference import Qwen3ReferenceRouter

    planner = BoundKVPlanner(profile_for(model), model, max_tokens=8, max_chunk_size=3)
    masks = [[False, False]] * 5 + [[True, False], [False, True], [True, True]]

    def replay(mode, plan=None):
        cache, outputs = DynamicCache(config=model.config), []
        with torch.no_grad():
            model(input_ids=torch.tensor([[2, 4, 5]]), past_key_values=cache, use_cache=True)
            with Qwen3ReferenceRouter(model, mode=mode, kv_chunk_size=3, kv_planner=plan) as router:
                for t, mask in enumerate(masks):
                    router.begin_decode(mask)
                    out = model(input_ids=torch.tensor([[6 + t]]), past_key_values=cache, use_cache=True)
                    router.end_decode()
                    outputs.append(out.logits[:, -1, :].clone())
        return torch.stack(outputs), cache, router.stats_dict()

    expected, expected_cache, _ = replay("lazy")
    actual, actual_cache, stats = replay("batched", planner)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=0)
    for observed, reference in zip(actual_cache.layers, expected_cache.layers):
        torch.testing.assert_close(observed.keys, reference.keys, atol=2e-4, rtol=0)
        torch.testing.assert_close(observed.values, reference.values, atol=2e-4, rtol=0)
    assert stats["planned_chunk_histogram"] == {2: 5, 1: 2}
    assert stats["deferred_cache_updates"] == stats["planned_materializations"] == 3
    assert stats["pending_positions_at_end"] == stats["pending_hidden_bytes_at_end"] == 0
    with pytest.raises(ValueError, match="runtime chunk cap"):
        Qwen3ReferenceRouter(model, mode="batched", kv_chunk_size=2, kv_planner=planner)


def test_planner_refuses_unobserved_horizon_before_cache_write(model):
    import torch
    from transformers import DynamicCache
    from frozen_skip.qwen3_reference import Qwen3ReferenceRouter
    planner = BoundKVPlanner(profile_for(model), model, max_tokens=2)
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        model(input_ids=torch.tensor([[2, 4, 5]]), past_key_values=cache, use_cache=True)
        with Qwen3ReferenceRouter(model, mode="batched", kv_planner=planner) as router:
            for token in (6, 7, 8):
                router.begin_decode([False, False])
                model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
                router.end_decode()
            before = cache.layers[1].keys.clone()
            with pytest.raises(ValueError, match="horizon"):
                router._materialize(1, cache)
            assert torch.equal(before, cache.layers[1].keys)
            assert len(router.pending[1]) == 3
