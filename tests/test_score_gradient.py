import pytest
import torch

from experiments.qwen3.run import rloo_loss
from frozen_skip.score_gradient import capture_score, combine_scores
from frozen_skip.qwen3_reference import make_mask_head, LAYERWISE_ROUTING_MODES


@pytest.mark.parametrize("routing", LAYERWISE_ROUTING_MODES)
def test_trajectory_score_gradient_matches_joint_autograd(routing):
    torch.manual_seed(1024)
    head = make_mask_head(8, 5, routing=routing)
    params = tuple(head.parameters())
    data = [[(torch.randn(1,8),torch.randn(1,8)) for _ in head.heads]
            for _ in range(4)]
    rewards = [.3,-.5,.9,.2]
    actions = [[float((i+j)%2) for j in range(len(head.heads))] for i in range(4)]
    def build(i):
        terms=[]
        for j,(shared,current) in enumerate(data[i]):
            logits=head.layer_logits(j,shared,current)
            probs=.05+.9*torch.sigmoid(logits)
            dist=torch.distributions.Bernoulli(probs=probs)
            terms.append(dist.log_prob(torch.tensor([actions[i][j]])).sum())
        return {"logp":torch.stack(terms).sum(),"reward":rewards[i]}
    baseline=rloo_loss([build(i) for i in range(4)])
    baseline.backward()
    expected=[p.grad.clone() for p in params]
    scores=[capture_score(build(i),params) for i in range(4)]
    assert all(not v.requires_grad and all(not g.requires_grad for g in gs) for v,gs in scores)
    actual=combine_scores(rewards,scores,params)
    assert torch.allclose(baseline.detach(),actual,atol=1e-6,rtol=1e-6)
    for p,g in zip(params,expected):
        assert torch.allclose(p.grad,g,atol=1e-6,rtol=1e-5)
