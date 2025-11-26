import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from omegaconf import OmegaConf
import query.query_uncertainty as qu

class DeterministicFake:
    def __init__(self, C=12):
        self.C = C
    def __call__(self, x, agg=False, k=1):
        B = x.shape[0]
        # deterministic per-sample seeds
        keys = (x.mean(dim=1) * 1e6).to(torch.int64).cpu().numpy()
        if k is None or k <= 1:
            out = torch.empty(B, self.C)
            for i in range(B):
                rs = np.random.RandomState(int(keys[i]) & 0x7fffffff)
                out[i] = torch.from_numpy(rs.randn(self.C).astype(np.float32))
            return out
        out = torch.empty(B, k, self.C)
        for i in range(B):
            rs = np.random.RandomState(int(keys[i]) & 0x7fffffff)
            out[i] = torch.from_numpy(rs.randn(k, self.C).astype(np.float32))
        return out

def test_bald_pareto_basic():
    cfg = OmegaConf.create({"query": {"name": "bald_pareto", "k_acq": 8}, "model": {"k": 8}, "data": {"multilabel": True}})
    N, C = 40, 12
    torch.manual_seed(0)
    X = torch.randn(N, 2048)
    Y = torch.zeros(N, C)
    ds = TensorDataset(X, Y)
    loader = DataLoader(ds, batch_size=10, shuffle=False)
    model = DeterministicFake(C=C)
    acq_f = qu.get_acq_function(cfg, model)
    post_f = qu.get_post_acq_function(cfg, device="cpu")
    inds, scores = qu.query_sampler(loader, acq_f, post_f, acq_size=5, device="cpu")
    assert len(inds) == 5
    assert np.unique(inds).shape[0] == 5