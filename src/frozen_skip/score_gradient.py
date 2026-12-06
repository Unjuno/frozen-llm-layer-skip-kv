"""Memory-bounded RLOO score accumulation across complete trajectories.

The backbone and sampled actions are detached. At fixed head parameters,
gradients of log-probabilities can be collected one trajectory at a time.
Only the parameter-sized gradients and scalar scores survive to the group
update. Floating point summation can differ from the joint autograd graph.
"""
from __future__ import annotations
import math
import torch


def capture_score(trajectory, parameters):
    """Release the trajectory graph before generating the next rollout."""
    logp = trajectory.pop("logp")
    if logp.numel() != 1 or not torch.isfinite(logp.detach()).item():
        raise RuntimeError("Non-finite or non-scalar trajectory score")
    gradients = tuple(g.detach() for g in torch.autograd.grad(logp, parameters))
    # Group-level clipping checks the combined gradient. Check each individual
    # score as well, including groups discarded by the quality gate.
    if not all(torch.isfinite(g).all().item() for g in gradients):
        raise RuntimeError("Non-finite trajectory score gradient")
    return logp.detach(), gradients


def combine_scores(rewards, scores, parameters):
    """Assign RLOO gradients; do not step the optimizer or clip here."""
    n = len(rewards)
    if n < 2 or len(scores) != n or not all(math.isfinite(x) for x in rewards):
        raise ValueError("Invalid RLOO group")
    weights = [-(r - sum(rewards[j] for j in range(n) if j != i)/(n-1))/n
               for i,r in enumerate(rewards)]
    loss = torch.stack([logp * w for (logp,_),w in zip(scores,weights)]).sum()
    with torch.no_grad():
        for j,p in enumerate(parameters):
            g = torch.zeros_like(p)
            for (_,grads),w in zip(scores,weights):
                g.add_(grads[j], alpha=w)
            p.grad = g
    return loss
