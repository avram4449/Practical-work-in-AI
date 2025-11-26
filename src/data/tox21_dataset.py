import torch
from torch.utils.data import Dataset
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

def smiles_to_ecfp6(smiles, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=n_bits)

class Tox21Dataset(Dataset):
    def __init__(self, csv_path, split="train", max_train_samples=None, seed=42, task_indices=None):
        df = pd.read_csv(csv_path)

        # Convert SMILES to ECFP6 fingerprints
        df['ecfp6'] = df['smiles'].apply(smiles_to_ecfp6)
        df = df[df['ecfp6'].notnull()]

        # Identify label columns (all except these)
        non_label_cols = {'Unnamed: 0', 'ID', 'inchikey', 'sdftitle', 'order', 'set', 'CVfold', 'smiles', 'ecfp6'}
        y_cols = [c for c in df.columns if c not in non_label_cols]

        # Filter by split (train or test or val)
        split_map = {"train": "training", "val": "validation", "test": "test"}
        filtered = df[df['set'] == split_map[split]].copy()

        # Subsample train set if requested
        if split == "train" and max_train_samples is not None:
            filtered = filtered.sample(n=min(max_train_samples, len(filtered)), random_state=seed).reset_index(drop=True)

        # Store X (features) and y (multi-label targets)
        self.X = np.array([np.array(fp) for fp in filtered['ecfp6']])
        y_full = filtered[y_cols].fillna(0).astype(np.float32).to_numpy()
        
        # Filter to specific tasks if requested
        if task_indices is not None:
            self.y = y_full[:, task_indices]
            self.num_classes = len(task_indices)
            self.task_indices = task_indices
        else:
            self.y = y_full
            self.num_classes = y_full.shape[1]
            self.task_indices = list(range(self.num_classes))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx], dtype=torch.float32), torch.tensor(self.y[idx], dtype=torch.float32)


# ============================================================================
# Active Learning Integration
# ============================================================================

def get_tox21_active_dm(cfg, filtered=False, no_val=False):
    """Create Tox21 datamodule for active learning."""
    from .data import TorchVisionDM
    from .active import ActiveLearningDataset
    
    # Define task filtering
    if filtered:
        task_indices = [0, 1, 4, 5, 10]
        num_classes = 5
        print("✓ Using FilteredTox21: 5 high-performing tasks")
        print(f"  Tasks: NR.AhR, NR.AR, NR.ER, NR.ER.LBD, SR.MMP")
    else:
        task_indices = None
        num_classes = 12
        print("✓ Using Full Tox21: 12 tasks")
    
    csv_path = cfg.data.get(
        'csv_path', 
        'C:/FILES/jku/Semester 6/Practical work/realistic-al-open-source/src/data/tox21_compoundData_wSmiles.csv'
    )
    
    # Create datasets
    base_train = Tox21Dataset(
        csv_path=csv_path,
        split='train',
        task_indices=task_indices,
        seed=cfg.trainer.seed
    )
    
    val_dataset = Tox21Dataset(
        csv_path=csv_path,
        split='val',
        task_indices=task_indices,
        seed=cfg.trainer.seed
    )
    
    test_dataset = Tox21Dataset(
        csv_path=csv_path,
        split='test',
        task_indices=task_indices,
        seed=cfg.trainer.seed
    )
    
    print(f"  Train: {len(base_train)} samples")
    print(f"  Val: {len(val_dataset)} samples")
    print(f"  Test: {len(test_dataset)} samples")
    
    # Wrap train in ActiveLearningDataset
    train_dataset = ActiveLearningDataset(base_train)
    train_dataset.n_classes = num_classes
    
    # Create TorchVisionDM
    datamodule = TorchVisionDM(
        data_root=cfg.trainer.data_root,
        val_split=0.0,
        batch_size=cfg.data.batch_size,
        dataset="tox21_custom",
        drop_last=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        shuffle=cfg.trainer.shuffle,
        min_train=cfg.active.min_train,
        active=True,
        random_split=False,
        num_classes=num_classes,
        transform_train=None,
        transform_test=None,
        shape=[2048],
        mean=(0.0,),
        std=(1.0,),
        seed=cfg.trainer.seed,
        persistent_workers=cfg.data.persistent_workers,
        timeout=cfg.trainer.timeout,
        val_size=0,
        balanced_sampling=False,
    )
    
    # Override datasets
    datamodule.train_dataset = train_dataset
    datamodule.val_dataset = val_dataset
    datamodule.test_dataset = test_dataset
    datamodule.num_classes = num_classes
    datamodule.dataset = "tox21_filtered" if filtered else "tox21"
    
    return datamodule
