"""
Filtered Tox21 dataset with only high-performing tasks.
Tasks: NR.AhR, NR.AR, NR.ER, NR.ER.LBD, SR.MMP
"""
import torch
import numpy as np
from .tox21 import Tox21Dataset

# High-performing task indices 
HIGH_PERF_TASKS = [0, 1, 4, 5, 10]  # NR.AhR, NR.AR, NR.ER, NR.ER.LBD, SR.MMP
TASK_NAMES = ["NR.AhR", "NR.AR", "NR.ER", "NR.ER.LBD", "SR.MMP"]


class FilteredTox21Dataset(Tox21Dataset):
    """Tox21 dataset filtered to only include 5 high-performing tasks."""
    
    def __init__(self, root, split='train', transform=None, **kwargs):
        super().__init__(root, split=split, transform=transform, **kwargs)
        
        self.task_indices = HIGH_PERF_TASKS
        self.num_classes = len(self.task_indices)
        self.task_names = TASK_NAMES
        
        print(f"FilteredTox21Dataset: Using {self.num_classes} tasks")
        print(f"  Tasks: {', '.join(TASK_NAMES)}")
        print(f"  Indices: {HIGH_PERF_TASKS}")
    
    def __getitem__(self, idx):
        """Return (features, filtered_labels)."""
        x, y_full = super().__getitem__(idx)
        
        # Filter labels to selected tasks only
        y_filtered = y_full[self.task_indices]
        
        return x, y_filtered
    
    @property
    def get_num_classes(self):
        """Return number of filtered classes."""
        return self.num_classes


def get_filtered_tox21_datamodule(cfg):
    """Factory function for filtered Tox21 datamodule."""
    from .tox21 import Tox21DataModule
    
    class FilteredTox21DataModule(Tox21DataModule):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.cfg.data.num_classes = 5  # Override to 5 classes
        
        def setup(self, stage=None):
            """Setup with filtered dataset."""
            if stage == 'fit' or stage is None:
                self.train_dataset = FilteredTox21Dataset(
                    root=self.cfg.data.root,
                    split='train',
                    transform=self.train_transform
                )
                self.val_dataset = FilteredTox21Dataset(
                    root=self.cfg.data.root,
                    split='val',
                    transform=self.test_transform
                )
            
            if stage == 'test' or stage is None:
                self.test_dataset = FilteredTox21Dataset(
                    root=self.cfg.data.root,
                    split='test',
                    transform=self.test_transform
                )
    
    return FilteredTox21DataModule(cfg)