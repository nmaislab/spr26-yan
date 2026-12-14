"""Server-side features and rejection step for full participation with fixed client order."""
from collections import deque

import torch
import torch.nn.functional as Fn

HISTORY = ("norm", "cos", "hist_peer_max_z", "root_cos_z", "temporal_cos")


def robust_z(v):
    med = v.median()
    mad = (v - med).abs().median() * 1.4826
    return (v - med) / (mad if mad > 0 else 1e-4)


def cos_matrix(A):
    An = A / A.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return An @ An.T


def client_features(U, hist, root_update, prev):
    """Per-participant features for detector studies (all target-class agnostic)."""
    n = len(U)
    k = max(1, round(n * 0.10))
    ref = torch.sort(U, 0)[0][k:n - k].mean(0)
    norms = U.norm(dim=1)
    cos = Fn.cosine_similarity(U, ref[None, :], dim=1)
    C = cos_matrix(U)
    C.fill_diagonal_(-2.0)
    top = torch.topk(C, 2, dim=1)[0]
    Hc = cos_matrix(hist)
    Hc.fill_diagonal_(-2.0)
    hmax = Hc.max(1)[0]
    rcos = Fn.cosine_similarity(U, root_update[None, :], dim=1)
    feats = {
        "norm": norms, "cos": cos,
        "sign": (torch.sign(U) == torch.sign(ref)[None, :]).float().mean(1),
        "cos_dev": robust_z(cos), "norm_dev": robust_z(norms),
        "peer_max": top[:, 0], "peer_top2": top.mean(1),
        "peer_max_z": robust_z(top[:, 0]), "peer_top2_z": robust_z(top.mean(1)),
        "hist_peer_max": hmax, "hist_peer_max_z": robust_z(hmax),
        "root_cos": rcos, "root_cos_z": robust_z(rcos),
        "temporal_cos": torch.tensor(
            [float(Fn.cosine_similarity(U[i], prev[i], dim=0)) if prev[i] is not None
             else 0.0 for i in range(n)], device=U.device),
    }
    return [{f: float(v[i]) for f, v in feats.items()} for i in range(n)]


class RoundFeatures:
    """Use a new instance per FL run. Include the current updates in cumulative history."""

    def __init__(self):
        self.round = 0
        self.last = None

    @torch.no_grad()
    def measure(self, updates, root_update):
        """Pass a client-by-parameter tensor and the trusted server delta for this round."""
        if self.last is None:
            self.total = torch.zeros_like(updates)
            self.last = [None] * len(updates)
            self.past = [deque(maxlen=2) for _ in updates]
        self.round += 1
        self.total += updates
        stats = client_features(updates, self.total, root_update, self.last)
        vectors = []
        for row, past in zip(stats, self.past):
            values = list(row.values())
            for lag in (1, 2):
                values.extend([past[-lag][k] for k in HISTORY] if len(past) >= lag else [0.] * 5)
            values.extend([int(len(past) >= 1), int(len(past) >= 2), self.round])
            vectors.append([float(format(v, ".4g")) for v in values])
            past.append(row)
        self.last = updates.clone()
        return vectors


@torch.no_grad()
def filtered_delta(updates, sizes, scores, threshold):
    """Weight accepted updates by local sample count. Hold the model if none survive."""
    weights = torch.as_tensor(sizes, device=updates.device, dtype=updates.dtype)
    scores = torch.as_tensor(scores, device=updates.device, dtype=torch.float64)
    if scores.shape != (len(updates),) or not torch.isfinite(scores).all():
        raise ValueError("Expected one finite score per client")
    weights = weights * (scores < threshold)
    if weights.sum() == 0:
        return torch.zeros_like(updates[0])
    return (updates * (weights / weights.sum())[:, None]).sum(dim=0)
