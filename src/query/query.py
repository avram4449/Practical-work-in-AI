import os
from typing import Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from data.base_datamodule import BaseDataModule
from query.storing import ActiveStore

from . import query_diversity, query_uncertainty


def enable_dropout_only(model):
    """Set Dropout layers to train mode, BatchNorm layers to eval mode."""
    from torch.nn.modules.dropout import _DropoutNd
    for m in model.modules():
        if isinstance(m, _DropoutNd):
            m.train()
        elif isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


class QuerySampler:
    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        count: Optional[int] = None,
        device: str = "cuda:0",
    ):
        """Carries functionality to query samples from the pool.
        acq_size is selected based on cfg.active.acq_size


        Args:
            cfg (DictConfig): config
            model (nn.Module): Model based on which query is performed
            count (Optional[int], optional): used for vis -- which iteration. Defaults to None.
            device (str, optional): _description_. Defaults to "cuda:0".
        """
        self.cfg = cfg
        self.count = count
        self.device = device
        self.m = cfg.active.m
        self.acq_size = cfg.active.acq_size
        self.acq_method = cfg.query.name
        self.model = model
        self.model = self.model.to(self.device)
        self.model.eval()

    def query_samples(
        self, datamodule: BaseDataModule, fastrandom: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Query samples with the selected Query Sampler for the Active Datamodule

        Args:
        datamodule (BaseDataModule): contains labeled and unlabeled data.

        Returns:
        Tuple[np.ndarray, np.ndarray]: Queries [pool_indices, rankvalue]
        """
        if self.acq_method == "random" and fastrandom:
            acq_inds = np.random.choice(
                np.arange(len(datamodule.train_set.pool)),
                size=self.cfg.active.acq_size,
                replace=False,
            )
            acq_vals = np.arange(self.cfg.active.acq_size) * -1

        else:
            pool_loader = datamodule.pool_dataloader(
                batch_size=datamodule.batch_size, m=self.m
            )

            labeled_loader = datamodule.labeled_dataloader(
                batch_size=datamodule.batch_size
            )


            acq_pool_inds, acq_vals = self.ranking_step(pool_loader, labeled_loader)
            
  
            acq_inds = datamodule.get_pool_indices(acq_pool_inds)
        

        return acq_inds, acq_vals

    def active_callback(
        self, datamodule: BaseDataModule, vis: bool = False
    ) -> ActiveStore:
        """Queries samples and evaluates model.
        
        Returns:
            ActiveStore with dataset indices (for labeling)
        """
        # Step 1: Get dataset indices and scores
        acq_dataset_inds, acq_vals = self.query_samples(datamodule)
        
        # Step 2: Convert dataset indices → pool indices for data extraction
        unlabeled_mask = datamodule.train_set.labelled == 0
        unlabeled_dataset_indices = np.where(unlabeled_mask)[0]
        
        # ✅ ВИПРАВЛЕННЯ: Створити словник для точного маппінгу
        dataset_to_pool_map = {
            dataset_idx: pool_idx 
            for pool_idx, dataset_idx in enumerate(unlabeled_dataset_indices)
        }
        
        # Map dataset indices to pool indices
        acq_pool_indices = np.array([dataset_to_pool_map[idx] for idx in acq_dataset_inds])
        
        # Step 3: Extract data using pool-relative indices
        acq_data, acq_labels = obtain_data_from_pool(
            datamodule.train_set.pool, 
            acq_pool_indices
        )
        
        # Step 4: Evaluate model
        n_labelled = datamodule.train_set.n_labelled
        accuracy_val = evaluate_accuracy(
            self.model, datamodule.val_dataloader(), device=self.device
        )
        accuracy_test = evaluate_accuracy(
            self.model, datamodule.test_dataloader(), device=self.device
        )

        if vis:
            try:
                vis_callback(
                    n_labelled,
                    acq_labels,
                    acq_data,
                    acq_vals,
                    datamodule.num_classes,
                    count=self.count,
                )
            except Exception as e:
                print(f"Visualization failed: {e}")

        # Step 5: Return dataset indices for labeling
        return ActiveStore(
            requests=acq_dataset_inds,
            n_labelled=n_labelled,
            accuracy_val=accuracy_val,
            accuracy_test=accuracy_test,
            labels=acq_labels,
        )

    def setup(self):
        pass

    def ranking_step(
        self, pool_loader: DataLoader, labeled_loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray]:
        acq_size = self.acq_size
        pool_len = len(pool_loader.dataset)
        
        # ✅ ВИДАЛЕНО ОБМЕЖЕННЯ - це тільки для логування
        print(f"DEBUG: Pool size for acquisition: {pool_len}")
        
        if pool_len == 0:
            raise ValueError("No unlabelled samples left in the pool for acquisition.")
        
        # ⚠️ ПРОБЛЕМА БУЛА ТУТ - pool_loader вже обмежений!
        # Потрібно перевірити datamodule.pool_dataloader()
        
        if self.acq_method.split("_")[0] in query_uncertainty.NAMES:
            prev_mode = self.model.training
            self.model.train()  
            enable_dropout_only(self.model)
            import torch

            with torch.no_grad():
                acq_function = query_uncertainty.get_acq_function(self.cfg, self.model)
                post_acq_function = query_uncertainty.get_post_acq_function(
                    self.cfg, device=self.device
                )
                acq_ind, acq_scores = query_uncertainty.query_sampler(
                    pool_loader,
                    acq_function,
                    post_acq_function,
                    acq_size=acq_size,
                    device=self.device,
                )
            
            if isinstance(acq_scores, np.ndarray) and np.allclose(acq_scores.var(), 0):
                print("WARNING: Acquisition scores variance is ~0 (uncertainty collapse).")
            if self.acq_method.startswith("bald") and getattr(self.cfg.active, "diversity_rerank", False):
                oversample = getattr(self.cfg.active, "diversity_oversample", 5)
                top_k = min(len(acq_scores), oversample * acq_size)
                top_inds = acq_ind[:top_k]
                # Extract features from model
                feat_list = []
                self.model.eval()
                with torch.no_grad():
                    for idx in top_inds:
                        x, _ = pool_loader.dataset[idx]
                        x = x.to(self.device).unsqueeze(0)
                        
                        # Try to get features; fallback to model output if get_features unavailable
                        try:
                            feats = self.model.model.get_features(x)
                        except AttributeError:
                            # Fallback: use logits as features (averaged over MC samples if available)
                            out = self.model(x, agg=False, k=1)
                            if out.dim() == 3:  # [1,K,C]
                                feats = out.mean(dim=1)  # [1,C]
                            else:
                                feats = out  # [1,C]
                        
                        feat_list.append(feats.cpu())
                feats = torch.cat(feat_list, dim=0)
                feats = torch.nn.functional.normalize(feats, dim=1)
                sel = []
                if feats.size(0) > 0:
                    dmat = 1 - feats @ feats.T 
                    sel.append(0)
                    while len(sel) < min(acq_size, feats.size(0)):
                        remaining = list(set(range(feats.size(0))) - set(sel))
                        min_d = dmat[remaining][:, sel].min(dim=1).values
                        next_idx = remaining[int(min_d.argmax().item())]
                        sel.append(next_idx)
                acq_ind = top_inds[sel]
                acq_scores = acq_scores[sel]
            self.model.train(prev_mode)

        elif self.acq_method.split("_")[0] in query_diversity.NAMES:
            acq_ind, acq_scores = query_diversity.query_sampler(
                self.cfg, self.model, labeled_loader, pool_loader, acq_size=acq_size
            )
        else:
            raise NotImplementedError()

        return acq_ind, acq_scores


def obtain_data_from_pool(pool: Dataset, indices: Iterable[int]):
    data, labels = [], []
    for ind in indices:
        sample = pool[ind]
        data.append(sample[0])
        labels.append(sample[1])
    data = torch.stack(data, dim=0)
    labels = torch.stack(labels)
    labels = labels.numpy()
    data = data.numpy()
    return data, labels


def evaluate_accuracy(model: torch.nn.Module, dataloader: DataLoader, device="cuda:0"):
    if dataloader is None:
        return 0
    total = 0
    correct = 0
    for batch in dataloader:
        with torch.no_grad():
            x, y = batch
            x = x.to(device)
            out = model(x)
            # Multi-label: apply sigmoid and threshold at 0.5
            pred = (torch.sigmoid(out) > 0.5).float().cpu()
            y = y.cpu()
            correct += (pred == y).float().sum().item()
            total += y.numel()
    return correct / total if total > 0 else 0
