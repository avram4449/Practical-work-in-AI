# Ensure src is on sys.path before any project imports
import os
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import inspect
import importlib
import torch
from torch.utils.data import TensorDataset, DataLoader
from omegaconf import OmegaConf
import numpy as np
import query.query_uncertainty as qu

# Deterministic fake model for testing (returns same outputs for same inputs)
class FakeModel:
    def __init__(self, C=12):
        self.C = C

    def __call__(self, x, agg=False, k=1):
        # x: tensor [B, D]
        B = x.shape[0]
        # Use stable per-sample seeds derived from input statistics
        means = (x.mean(dim=1) * 1e6).to(torch.int64).cpu().numpy()
        if k is None or k <= 1:
            out = torch.empty(B, self.C)
            for i in range(B):
                seed = int(int(means[i]) & 0x7fffffff)
                rs = np.random.RandomState(seed)
                out[i] = torch.from_numpy(rs.randn(self.C).astype(np.float32))
            return out
        out = torch.empty(B, k, self.C)
        for i in range(B):
            seed = int(int(means[i]) & 0x7fffffff)
            rs = np.random.RandomState(seed)
            out[i] = torch.from_numpy(rs.randn(k, self.C).astype(np.float32))
        return out

# create fake cfg
cfg = OmegaConf.create({
    "query": {
        "name": "bald_rank",
        "k_acq": 20,
        "rank_agg": "mean",
        "rank_method": "dense",
        "rank_weight_mode": "none"
    },
    "model": {
        "k": 20
    },
    "data": {
        "multilabel": True
    }
})

# create small fake pool (50 samples) and dataloader expected by query_sampler (batches of (x,y))
BATCH = 10
N = 50
C = 12
# random inputs and dummy labels (inputs deterministic across runs due to fixed torch seed)
torch.manual_seed(0)
X = torch.randn(N, 2048)
Y = torch.zeros(N, C)
ds = TensorDataset(X, Y)
loader = DataLoader(ds, batch_size=BATCH, shuffle=False)

# get acquisition and post functions
pt_model = FakeModel(C=C)
acq_f = qu.get_acq_function(cfg, pt_model)
post_f = qu.get_post_acq_function(cfg, device="cpu")

# compute raw scores for all samples (concatenated order)
all_scores = []
for batch in loader:
    s = acq_f(batch[0])
    all_scores.extend(s)
all_scores = np.asarray(all_scores)

# reference top-K (raw)
K = 5
ref_topk = np.argsort(all_scores)[-K:][::-1]

# ask post_acq_function what it would select (if it accepts 1D scores)
pos_sel, sel_scores = post_f(all_scores, K)
pos_sel = np.asarray(pos_sel, dtype=int)
sel_scores = np.asarray(sel_scores, dtype=float)

# run query_sampler (uses post_acq_function internally)
inds, scores = qu.query_sampler(loader, acq_f, post_f, acq_size=K, device="cpu")

# Deterministic fallback: top-K by raw score mapped to oracle indices
ds = loader.dataset
if hasattr(ds, "indices"):
    ordered_oracle = np.asarray(ds.indices)
else:
    ordered_oracle = np.arange(len(ds))
fallback_oracle = ordered_oracle[ref_topk]

# Sanity assertions
assert isinstance(inds, np.ndarray)
assert isinstance(scores, np.ndarray)
assert inds.shape[0] == K
assert scores.shape[0] == K
assert np.unique(inds).shape[0] == K
assert inds.min() >= 0 and inds.max() < N
# Ensure mapping matches (this is the core check)
assert np.array_equal(np.sort(fallback_oracle), np.sort(inds)), "Mismatch between mapped raw top-K and query_sampler output"