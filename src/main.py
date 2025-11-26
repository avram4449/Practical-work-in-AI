import warnings
import os

# ✅ SUPPRESS ALL WARNINGS FROM PL_BOLTS
os.environ['PYTHONWARNINGS'] = 'ignore::FutureWarning'
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="pl_bolts")

try:
    from pl_bolts.utils.warnings import UnderReviewWarning
    warnings.filterwarnings("ignore", category=UnderReviewWarning)
except ImportError:
    pass  

import math
import time
from typing import Callable

import hydra
import numpy as np
import pandas as pd
from loguru import logger
from omegaconf import DictConfig

import utils
from data.base_datamodule import BaseDataModule
from run_training import get_torchvision_dm, label_active_dm
from trainer import ActiveTrainingLoop
from utils import config_utils
from utils.log_utils import setup_logger


@hydra.main(config_path="./config", config_name="config", version_base="1.1")
def main(cfg: DictConfig):
    setup_logger()
    logger.info("Start logging")
    config_utils.print_config(cfg)
    logger.info("Set seed")
    utils.set_seed(cfg.trainer.seed)

    active_loop(
        cfg,
        ActiveTrainingLoop,
        get_torchvision_dm,
        cfg.active.num_labelled,
        cfg.active.balanced,
        cfg.active.acq_size,
        cfg.active.num_iter,
    )


@logger.catch
def active_loop(
    cfg: DictConfig,
    ActiveTrainingLoop=ActiveTrainingLoop,
    get_active_dm_from_config: Callable[
        [DictConfig, bool], BaseDataModule
    ] = get_torchvision_dm,
    num_labelled: int = 100,
    balanced: bool = True,
    acq_size: int = 10,
    num_iter: int = 0,
):
    """Perform Active Learning over multiple loops.

    Args:
        cfg (DictConfig): config from main
        ActiveTrainingLoop (Class, optional): Class that defines what happens during the training. Defaults to ActiveTrainingLoop.
        get_active_dm_from_config (Callable, optional): class returning a datamodule usable for active learning. Defaults to get_torchvision_dm.
        num_labelled (int, optional): starting budget for active learning. Defaults to 100.
        balanced (bool, optional): whether starting budget is drawn balanced. Defaults to True.
        acq_size (int, optional): query size in each active learning loop. Defaults to 10.
        num_iter (int, optional): number of active learning loops. Defaults to 0.
    """
    logger.info("Instantiating Datamodule")
    datamodule = get_active_dm_from_config(cfg)
    label_active_dm(cfg, num_labelled, balanced, datamodule)

    if num_iter == 0:
        num_iter = math.ceil(len(datamodule.train_set) / acq_size)

    active_stores = []
    metric_paths = []
    for i in range(num_iter):
        logger.info("Start Active Loop {}".format(i))
        training_loop = ActiveTrainingLoop(
            cfg, count=i, datamodule=datamodule
        )
        logger.info("Start Training of Loop {}".format(i))
        training_loop.main()
        if training_loop.trainer.interrupted:
            return
        logger.info("Start Acquisition of Loop {}".format(i))
        active_store = training_loop.active_callback()
        datamodule.train_set.label(active_store.requests)
        active_stores.append(active_store)
        training_loop.log_save_dict()
        cfg.active.num_labelled += cfg.active.acq_size
        logger.info("Finalized Loop {}".format(i))
        metric_paths.append(training_loop.log_dir)
        del training_loop
        time.sleep(1)

    store_path = "."
    metrics_df = []
    
    logger.info(f"Collecting test metrics from {len(metric_paths)} loops")
    
    for i, metric_path in enumerate(metric_paths):
        metric_csv_path = os.path.join(metric_path, "metrics.csv")
        
        if not os.path.exists(metric_csv_path):
            logger.warning(f"Metrics file not found: {metric_csv_path}")
            continue
        
        # Read metrics for this loop
        metric_df = pd.read_csv(metric_csv_path)
        
        # ✅ Filter only test columns
        test_cols = [col for col in metric_df.columns if 'test/' in col]
        
        if not test_cols:
            logger.warning(f"No test columns found in {metric_csv_path}")
            logger.warning(f"Available columns: {metric_df.columns.tolist()}")
            continue
        
        # ✅ Take LAST row (final epoch results)
        last_row = metric_df[test_cols].iloc[-1].to_dict()
        last_row['iteration'] = i
        
        # Also include num_labelled if available
        if 'num_labelled' in metric_df.columns:
            last_row['num_labelled'] = metric_df['num_labelled'].iloc[-1]
        else:
            # Calculate from cfg
            last_row['num_labelled'] = cfg.active.num_labelled + (i * cfg.active.acq_size)
        
        metrics_df.append(last_row)
        logger.info(f"Loop {i}: test/acc={last_row.get('test/acc', 'N/A'):.4f}, "
                   f"test/auc_macro={last_row.get('test/auc_macro', 'N/A'):.4f}")
    
    if not metrics_df:
        logger.error("No test metrics found in any loop!")
        return
    
    metrics_df = pd.DataFrame(metrics_df)
    
    col_order = ['iteration', 'num_labelled'] + [col for col in metrics_df.columns 
                                                   if col not in ['iteration', 'num_labelled']]
    metrics_df = metrics_df[col_order]
    
    metrics_df.to_csv(os.path.join(store_path, "test_metrics.csv"), index=False)
    logger.info(f"✅ Saved test_metrics.csv with {len(metrics_df)} iterations")
    
    n_classes = cfg.data.num_classes
    auc_cols = [col for col in metrics_df.columns 
                if 'test/auc_class' in col or 'test_auc_class' in col]
    
    if auc_cols:
        logger.info(f"Found {len(auc_cols)} per-class AUC columns")
        long_df = metrics_df[['iteration', 'num_labelled'] + auc_cols].copy()
        
        long_df = long_df.melt(
            id_vars=['iteration', 'num_labelled'], 
            value_vars=auc_cols,
            var_name='class', 
            value_name='auc'
        )
        
        long_df['class'] = long_df['class'].str.extract(r'class[_]?(\d+)', expand=False).astype(int)
        
        long_df = long_df[['iteration', 'num_labelled', 'class', 'auc']]
        
        long_df.to_csv(os.path.join(store_path, "test_metrics_long.csv"), index=False)
        logger.info(f"✅ Saved test_metrics_long.csv with {len(long_df)} rows "
                   f"({len(metrics_df)} iterations × {n_classes} classes)")
    else:
        logger.warning("⚠️ No per-class AUC columns found. Only macro AUC available.")
        logger.warning(f"Available test columns: {[col for col in metrics_df.columns if 'test' in col]}")

    logger.success("Active Loop was finalized")


if __name__ == "__main__":
    main()
