import math
from typing import Callable, Tuple, Optional
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader  # ADD THIS LINE
from omegaconf import DictConfig
from scipy.stats import rankdata

from utils.tensor import to_numpy

from .batchbald_redux.batchbald import get_batchbald_batch

### IMPLEMENTATION
# Add name of uncerainty method here and add computation _get_xxx_function.
NAMES = ["bald", "entropy", "random", "batchbald", "variationratios"]


def bald_bernoulli(
    logits_mc: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    agg: str = "mean",
    topk: Optional[int] = None,
):
    """
    Bernoulli (multi-label) BALD with flexible aggregation.
    logits_mc: [B,K,C] or [B,1,C]
    weights: optional per-class weights [C] (will be normalized)
    agg: "mean" | "weighted" | "topk_mean" | "max"
    topk: used when agg == "topk_mean" (e.g., 3)
    Returns: [B] scores
    """
    if logits_mc.dim() == 2:
        logits_mc = logits_mc.unsqueeze(1) 
    probs = torch.sigmoid(logits_mc)              
    mean_p = probs.mean(dim=1)                    
    eps = 1e-8
    H_mean = - (mean_p * torch.log(mean_p + eps) + (1 - mean_p) * torch.log(1 - mean_p + eps))  
    H_each = - (probs * torch.log(probs + eps) + (1 - probs) * torch.log(1 - probs + eps))      
    E_H = H_each.mean(dim=1)                      
    MI = H_mean - E_H                             

    if agg == "max":
        return MI.max(dim=1).values 

    if agg == "topk_mean":
        k = topk if topk is not None else max(1, MI.shape[1] // 4)
        top_vals, _ = MI.topk(k=min(k, MI.shape[1]), dim=1)
        return top_vals.mean(dim=1)

    if agg == "weighted" and weights is not None:
        w = weights
        if w.dim() == 1:
            w = w / (w.sum() + eps)
            w = w.view(1, -1)       
        return (MI * w).sum(dim=1)  

    return MI.mean(dim=1)            


def get_multitask_rank_acq(cfg: DictConfig, pt_model) -> Callable[[torch.Tensor], np.ndarray]:
    """Return acquisition function that computes per-class MI, converts to ranks and aggregates ranks.

    Behavior:
      - compute per-sample-per-class MI (BALD bernoulli)
      - optionally weight classes (cfg.query.rank_weight_mode)
      - convert per-class MI to ranks (highest MI -> rank 1) using scipy.stats.rankdata
      - aggregate ranks per sample (mean or median) -> lower is more uncertain (selected first)
      - return scores where higher = more uncertain (so post_acq selects top K by descending score)
    """
    raw_name = str(getattr(cfg.query, "name", "bald_rank")).lower()
    k_acq = int(getattr(cfg.query, "k_acq", getattr(cfg.model, "k", 20)))
    rank_agg = str(getattr(cfg.query, "rank_agg", "mean")).lower()  # mean | median
    rank_method = str(getattr(cfg.query, "rank_method", "dense")).lower()  # dense|ordinal|average|min|max
    rank_weight_mode = str(getattr(cfg.query, "rank_weight_mode", "none")).lower()  # none|pos_weight|sqrt_pos_weight|inv_pos_weight

    # prepare optional per-class weights (numpy)
    weights = None
    if rank_weight_mode != "none":
        if hasattr(cfg, "model") and hasattr(cfg.model, "class_weights"):
            weights = np.array(cfg.model.class_weights)

    def _acq_multitask(x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> np.ndarray:
        with torch.no_grad():
            out = pt_model(x, agg=False, k=k_acq)
            if isinstance(out, torch.Tensor) and out.dim() == 2:
                out = out.unsqueeze(1)

            probs = torch.sigmoid(out)
            mean_p = probs.mean(dim=1)
            eps = 1e-8
            H_mean = - (mean_p * torch.log(mean_p + eps) + (1 - mean_p) * torch.log(1 - mean_p + eps))
            H_each = - (probs * torch.log(probs + eps) + (1 - probs) * torch.log(1 - probs + eps))
            E_H = H_each.mean(dim=1)
            MI = (H_mean - E_H).cpu().numpy()
            
            # **ADD: Debug dump (same as pareto)**
            if getattr(cfg, "debug_dump_mi", False):
                dump_dir = Path("C:/temp/mi_dumps")
                dump_dir.mkdir(parents=True, exist_ok=True)
                dump_id = len(list(dump_dir.glob("mi_dump_*.npz")))
                np.savez(
                    dump_dir / f"mi_dump_{dump_id:04d}.npz",
                    MI=MI,
                    MC_std=probs.std(dim=1).cpu().numpy(),
                    probs=probs.mean(dim=1).cpu().numpy()
                )
            
            # Apply per-sample mask if targets provided
            mask = None
            if targets is not None:
                mask = (~torch.isnan(targets)).cpu().numpy()
                MI = MI * mask
            
            if weights is not None:
                MI = MI * weights.reshape(1, -1)
            
            def ranks_for_row(row):
                if mask is not None:
                    valid_indices = row > 0
                    if valid_indices.sum() == 0:
                        return np.zeros_like(row)
                    ranks = np.zeros_like(row)
                    ranks[valid_indices] = rankdata(-row[valid_indices], method=rank_method)
                else:
                    ranks = rankdata(-row, method=rank_method)
                return ranks
            
            ranks = np.apply_along_axis(ranks_for_row, 1, MI)
            
            if rank_agg == "median":
                if mask is not None:
                    agg_ranks = np.array([np.median(r[r > 0]) if (r > 0).any() else 0 for r in ranks])
                else:
                    agg_ranks = np.median(ranks, axis=1)
            else:
                if mask is not None:
                    agg_ranks = np.array([r[r > 0].mean() if (r > 0).any() else 0 for r in ranks])
                else:
                    agg_ranks = ranks.mean(axis=1)
            
            scores = -agg_ranks.astype(float)
            return scores
    
    return _acq_multitask


def get_acq_function(cfg, pt_model):
    """
    Return acquisition function callable(batch_tensor) -> np.ndarray.
    Routes on cfg.query.name and cfg.query.hybrid_bald_ratio.
    """
    raw_name = str(getattr(cfg, "query", {}).get("name", "bald_rank")).lower()
    
    # Check for hybrid mode first (if hybrid_bald_ratio is set or "hybrid" in name)
    hybrid_ratio = getattr(cfg.query, "hybrid_bald_ratio", None)
    if hybrid_ratio is not None or "hybrid" in raw_name:
        # Determine base acquisition (rank or pareto)
        if "pareto" in raw_name:
            base_fn = get_multitask_pareto_acq(cfg, pt_model)
        else:
            base_fn = get_multitask_rank_acq(cfg, pt_model)
        return get_hybrid_acq(cfg, pt_model, base_fn)
    
    # Standard routing
    if "rank" in raw_name:
        return get_multitask_rank_acq(cfg, pt_model)
    if "pareto" in raw_name and "get_multitask_pareto_acq" in globals():
        return get_multitask_pareto_acq(cfg, pt_model)
    if "random" in raw_name:
        def _random_acq(x):
            return np.random.rand(x.shape[0])
        return _random_acq
    if "weighted" in raw_name and "rank" in raw_name:
        return get_multitask_weighted_rank_acq(cfg, pt_model)  # НОВИЙ
    # fallback to rank acquisition
    return get_multitask_rank_acq(cfg, pt_model)


def get_post_acq_function(cfg: DictConfig, device: str = "cpu"):
    """
    Return a post-processing function that selects top-K positions from raw scores.
    post(scores, k) -> (positions, sel_scores)
    - scores: 1D numpy array or torch tensor of length N (higher is better)
    - k: desired number of selections
    Positions are returned in descending-score order (numpy array of ints).
    """
    def _post(scores, k):
        # convert to numpy 1D
        if isinstance(scores, torch.Tensor):
            scores_np = scores.detach().cpu().numpy().ravel()
        else:
            scores_np = np.asarray(scores).ravel()
        N = scores_np.shape[0]
        if k is None or k <= 0:
            return np.array([], dtype=int), np.array([], dtype=float)
        k = min(int(k), N)
        # argsort ascending, pick last k and reverse -> descending
        idx = np.argsort(scores_np)[-k:][::-1]
        sel_scores = scores_np[idx]
        return np.asarray(idx, dtype=int), np.asarray(sel_scores, dtype=float)

    return _post


def query_sampler(pool_loader: DataLoader, acq_function: Callable, post_acq_function: Callable, acq_size: int, device: str = "cpu"):
    """
    Scan pool_loader, compute per-sample acquisition scores using acq_function,
    then use post_acq_function to pick top-acq_size indices.
    Returns:
      (selected_positions, selected_scores)
    where positions are indices in the concatenated pool (0..N-1).
    """
    all_scores = []
    pos = 0
    for batch in pool_loader:
        # assume batch is (x, y) or (x,)
        if isinstance(batch, (list, tuple)):
            x = batch[0]
        else:
            x = batch
        # move to device if tensor
        if isinstance(x, torch.Tensor):
            x = x.to(device)
        # compute scores (acq_function may return torch tensor or numpy)
        s = acq_function(x)
        if isinstance(s, torch.Tensor):
            s = s.detach().cpu().numpy().ravel()
        else:
            s = np.asarray(s).ravel()
        # append in-order; record positions for this batch
        all_scores.extend(s.tolist())
        pos += s.shape[0]
    all_scores = np.asarray(all_scores, dtype=float)
    # select top-k positions via post_acq_function (which returns indices into this array)
    sel_pos, sel_scores = post_acq_function(all_scores, acq_size)
    sel_pos = np.asarray(sel_pos, dtype=int)
    sel_scores = np.asarray(sel_scores, dtype=float)
    return sel_pos, sel_scores


def _nondominated_fronts(values: np.ndarray) -> np.ndarray:
    """
    Simple nondominated sort on a 2D array (N, C). Higher is better for each objective.
    Returns front index per row (0 = Pareto front).
    """
    N = values.shape[0]
    fronts = np.full(N, -1, dtype=int)
    remaining = set(range(N))
    cur = 0
    while remaining:
        non_dom = []
        for i in list(remaining):
            dominated = False
            for j in remaining:
                if j == i:
                    continue
                # j dominates i if j >= i on all objectives and > on at least one
                if np.all(values[j] >= values[i]) and np.any(values[j] > values[i]):
                    dominated = True
                    break
            if not dominated:
                non_dom.append(i)
        if len(non_dom) == 0:
            # numerical degenerate case: pick one
            idx = remaining.pop()
            fronts[idx] = cur
            cur += 1
            continue
        for idx in non_dom:
            fronts[idx] = cur
            remaining.remove(idx)
        cur += 1
    return fronts


def get_multitask_pareto_acq(cfg: DictConfig, pt_model) -> Callable[[torch.Tensor], np.ndarray]:
    """
    Pareto acquisition: compute per-class MI, nondominated sort within the batch,
    then return scores where front0 is best (higher score).
    Tie-break: add tiny mean-MI term.
    """
    k_acq = int(getattr(cfg.query, "k_acq", getattr(cfg.model, "k", 20)))
    weight_mode = str(getattr(cfg.query, "rank_weight_mode", "none")).lower()

    # optional per-class weights (same approach as rank-acq)
    weights = None
    if weight_mode != "none" and hasattr(pt_model, "pos_weight"):
        pw = getattr(pt_model, "pos_weight", None)
        if pw is not None:
            with torch.no_grad():
                if weight_mode == "pos_weight":
                    w = pw.clone().float()
                elif weight_mode == "sqrt_pos_weight":
                    w = pw.clone().float().sqrt()
                elif weight_mode == "inv_pos_weight":
                    w = (1.0 / (pw.clone().float().clamp(min=1e-6)))
                else:
                    w = None
                if w is not None:
                    weights = w.cpu().numpy()

    def _acq_pareto(x: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            out = pt_model(x, agg=False, k=k_acq)  # [B,K,C] or [B,1,C] or [B,C]
            if isinstance(out, torch.Tensor) and out.dim() == 2:
                out = out.unsqueeze(1)
            probs = torch.sigmoid(out)              # [B,K,C]
            mean_p = probs.mean(dim=1)              # [B,C]
            eps = 1e-8
            H_mean = - (mean_p * torch.log(mean_p + eps) + (1 - mean_p) * torch.log(1 - mean_p + eps))
            H_each = - (probs * torch.log(probs + eps) + (1 - probs) * torch.log(1 - probs + eps))
            E_H = H_each.mean(dim=1)
            MI = (H_mean - E_H).cpu().numpy()       # [B,C]

            # Debug: dump MI and MC std periodically
            if getattr(cfg, "debug_dump_mi", False):
                dump_dir = Path("C:/temp/mi_dumps")
                dump_dir.mkdir(parents=True, exist_ok=True)
                dump_id = len(list(dump_dir.glob("mi_dump_*.npz")))
                np.savez(
                    dump_dir / f"mi_dump_{dump_id:04d}.npz",
                    MI=MI,
                    MC_std=probs.std(dim=1).cpu().numpy(),
                    probs=probs.mean(dim=1).cpu().numpy()  # Add mean predictions [B,C]
                )

            if weights is not None:
                MI = MI * weights.reshape(1, -1)

            # compute nondominated fronts across classes for the batch
            fronts = _nondominated_fronts(MI)  # 0..F

            # tie-break with mean MI (higher preferred). We create score:
            # score = -front + mean_MI * tiny_factor
            mean_mi = MI.mean(axis=1)
            tiny = 1e-6
            scores = -fronts.astype(float) + (mean_mi * tiny)

            return scores

    return _acq_pareto


def get_hybrid_acq(cfg: DictConfig, pt_model, base_acq_fn: Callable) -> Callable[[torch.Tensor], np.ndarray]:
    """
    Hybrid acquisition: select fraction by BALD uncertainty, rest randomly.
    cfg.query.hybrid_bald_ratio: fraction to select by BALD (default 0.5)
    """
    hybrid_ratio = float(getattr(cfg.query, "hybrid_bald_ratio", 0.5))
    
    def _hybrid_acq(x: torch.Tensor) -> np.ndarray:
        # Get BALD scores
        bald_scores = base_acq_fn(x)
        
        # Add random noise proportional to (1 - hybrid_ratio)
        # Higher ratio = trust BALD more, lower = trust random more
        random_component = np.random.rand(bald_scores.shape[0])
        hybrid_scores = hybrid_ratio * bald_scores + (1 - hybrid_ratio) * random_component
        
        return hybrid_scores
    
    return _hybrid_acq

def get_multitask_weighted_rank_acq(cfg: DictConfig, pt_model) -> Callable[[torch.Tensor], np.ndarray]:
    """
    Weighted rank: як rank, але з можливістю пріоритизувати певні завдання.
    
    Приклад: якщо task_weights = [2.0, 1.0, 1.0], то Task 0 в 2 рази важливіший.
    """
    k_acq = int(getattr(cfg.query, "k_acq", getattr(cfg.model, "k", 20)))
    rank_agg = str(getattr(cfg.query, "rank_agg", "mean")).lower()
    rank_method = str(getattr(cfg.query, "rank_method", "dense")).lower()
    
    # Отримати ваги з конфігу
    task_weights = getattr(cfg.query, "task_weights", None)
    
    def _acq_weighted(x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> np.ndarray:
        with torch.no_grad():
            # 1. Обчислити MI по кожному завданню (так само як у rank)
            out = pt_model(x, agg=False, k=k_acq)
            if isinstance(out, torch.Tensor) and out.dim() == 2:
                out = out.unsqueeze(1)
            
            probs = torch.sigmoid(out)
            mean_p = probs.mean(dim=1)
            eps = 1e-8
            H_mean = - (mean_p * torch.log(mean_p + eps) + (1 - mean_p) * torch.log(1 - mean_p + eps))
            H_each = - (probs * torch.log(probs + eps) + (1 - probs) * torch.log(1 - probs + eps))
            E_H = H_each.mean(dim=1)
            MI = (H_mean - E_H).cpu().numpy()  # [B, C]
            
            # Debug dump
            if getattr(cfg, "debug_dump_mi", False):
                dump_dir = Path("C:/temp/mi_dumps")
                dump_dir.mkdir(parents=True, exist_ok=True)
                dump_id = len(list(dump_dir.glob("mi_dump_*.npz")))
                np.savez(
                    dump_dir / f"mi_dump_{dump_id:04d}.npz",
                    MI=MI,
                    MC_std=probs.std(dim=1).cpu().numpy(),
                    probs=probs.mean(dim=1).cpu().numpy()
                )
            
            # 2. Застосувати маску (якщо є missing labels)
            mask = None
            if targets is not None:
                mask = (~torch.isnan(targets)).cpu().numpy()
                MI = MI * mask
            
            # 3. Конвертувати в ранги по кожному завданню
            B, C = MI.shape
            ranks = np.zeros_like(MI)
            
            def ranks_for_row(row):
                if mask is not None:
                    valid_indices = row > 0
                    if valid_indices.sum() == 0:
                        return np.zeros_like(row)
                    result = np.zeros_like(row)
                    result[valid_indices] = rankdata(-row[valid_indices], method=rank_method)
                else:
                    result = rankdata(-row, method=rank_method)
                return result
            
            ranks = np.apply_along_axis(ranks_for_row, 1, MI)  # [B, C]
            
            # 4. ГОЛОВНА ВІДМІННІСТЬ: зважений середній ранг
            if task_weights is not None:
                weights = np.array(task_weights, dtype=float)
                if len(weights) != C:
                    raise ValueError(f"task_weights length {len(weights)} != num_tasks {C}")
                # Нормалізувати ваги (сума = 1)
                weights = weights / (weights.sum() + eps)
            else:
                # Якщо ваг немає, однакові для всіх (= звичайному rank)
                weights = np.ones(C) / C
            
            # Зважений середній ранг
            if mask is not None:
                # З маскою: враховувати тільки valid завдання
                weighted_avg_rank = np.array([
                    (r[r > 0] * weights[r > 0]).sum() / weights[r > 0].sum() 
                    if (r > 0).any() else 0 
                    for r in ranks
                ])
            else:
                # Без маски: просто зважене середнє
                weighted_avg_rank = (ranks * weights).sum(axis=1)
            
            # 5. Повернути негативний (вищий скор = краще)
            scores = -weighted_avg_rank.astype(float)
            return scores
    
    return _acq_weighted