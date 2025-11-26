import os
import sys
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from omegaconf import OmegaConf

# ensure src is on path for tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import query.query_uncertainty as qu

class FakeModel:
    """Fake model matching AbstractClassifier(x, agg=False, k=K) -> logits [B,K,C]"""
    def __init__(self, C=12, seed=0):
        self.C = C
        torch.manual_seed(seed)

    def __call__(self, x, agg=False, k=1):
        B = x.shape[0]
        if k is None or k <= 1:
            return torch.randn(B, self.C)
        return torch.randn(B, k, self.C)

def test_bald_rank_selection():
    # cfg for rank acquisition
    cfg = OmegaConf.create({
        "query": {
            "name": "bald_rank",
            "k_acq": 8,
            "rank_agg": "mean",
            "rank_method": "dense",
            "rank_weight_mode": "none"
        },
        "model": {"k": 8},
        "data": {"multilabel": True}
    })

    N = 30
    B = 10
    C = 12
    X = torch.randn(N, 2048)
    Y = torch.zeros(N, C)
    ds = TensorDataset(X, Y)
    loader = DataLoader(ds, batch_size=B, shuffle=False)

    pt_model = FakeModel(C=C, seed=42)
    acq_f = qu.get_acq_function(cfg, pt_model)
    post_f = qu.get_post_acq_function(cfg, device="cpu")

    inds, scores = qu.query_sampler(loader, acq_f, post_f, acq_size=5, device="cpu")

    # basic assertions
    assert isinstance(inds, np.ndarray)
    assert isinstance(scores, np.ndarray)
    assert inds.shape[0] == 5
    assert scores.shape[0] == 5
    # unique and in-range
    assert np.unique(inds).shape[0] == 5
    assert inds.min() >= 0 and inds.max() < N

    # sanity: compute all scores and check top-5 overlap with returned inds
    all_scores = []
    for batch in loader:
        s = acq_f(batch[0])
        all_scores.extend(s)
    all_scores = np.asarray(all_scores)
    top5 = np.argsort(all_scores)[-5:][::-1]
    # returned inds are positions in concatenated stream; ensure some overlap
    assert len(set(inds.tolist()).intersection(set(top5.tolist()))) >= 1