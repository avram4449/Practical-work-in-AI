from typing import Tuple
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn

from .abstract_classifier import AbstractClassifier

# Import MLP from networks
try:
    from .networks.mlp import MLP as FCNet
    USE_MLP = True
except ImportError:
    USE_MLP = False
    class FCNet(nn.Module):
        def __init__(self, config, num_classes, data_shape):
            super().__init__()
            input_dim = data_shape[0] if isinstance(data_shape, (list, tuple)) else data_shape
            dropout_p = float(getattr(config.model, "dropout", 0.5))
            
            self.model = nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.ReLU(),
                nn.Dropout(dropout_p),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(dropout_p),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout_p),
                nn.Linear(128, num_classes)
            )
        
        def forward(self, x):
            return self.model(x)

class BayesianModule(AbstractClassifier):
    def __init__(self, cfg, num_classes=None):
        # **STEP 1: Override num_classes in config BEFORE anything else**
        if num_classes is not None:
            cfg.data.num_classes = num_classes
        
        # **STEP 2: Get final num_classes from config**
        final_num_classes = int(cfg.data.num_classes)
        
        # **STEP 3: Call parent __init__ with num_classes as keyword argument**
        super().__init__(num_classes=final_num_classes)
        
        # **STEP 4: Save hyperparameters AFTER super().__init__()**
        self.save_hyperparameters(cfg)
        
        # **STEP 5: Now build the model**
        config = cfg
        
        # Convert OmegaConf types to native Python types
        data_shape = config.data.shape
        if isinstance(data_shape, (list, tuple)) or OmegaConf.is_list(data_shape):
            input_dim = int(OmegaConf.to_container(data_shape)[0])
        else:
            input_dim = int(data_shape)
        
        dropout_p = float(getattr(config.model, "dropout", 0.5))
        
        # Instantiate model with correct num_classes
        if USE_MLP:
            self.model = FCNet(
                dim_in=input_dim,
                dim_out=final_num_classes,
                hidden_dims=(512, 256, 128),
                non_lin=nn.ReLU,
                dropout_p=dropout_p
            )
        else:
            self.model = FCNet(config, final_num_classes, config.data.shape)
        
        self.k = int(getattr(config.model, "k", 20))
        self.dropout = dropout_p
        self.temperature = float(getattr(config.model, "temperature", 1.0))
        self.cfg = cfg
    
    def forward(self, x, agg=True, k=1):
        """Forward with MC dropout."""
        def enable_dropout(m):
            if isinstance(m, torch.nn.Dropout):
                m.train()
        
        self.apply(enable_dropout)
        
        if k is None:
            k = self.k
        
        use_temperature = not self.training and self.temperature != 1.0
        
        if k == 1:
            logits = self.model(x)
            if use_temperature:
                logits = logits / self.temperature
            return logits if agg else logits.unsqueeze(1)
        else:
            logits_list = [self.model(x) for _ in range(k)]
            if use_temperature:
                logits_list = [l / self.temperature for l in logits_list]
            
            stacked = torch.stack(logits_list, dim=1)
            return stacked.mean(dim=1) if agg else stacked
    
    def get_features(self, x):
        """Extract penultimate layer features."""
        if hasattr(self.model, 'get_features'):
            return self.model.get_features(x)
        if hasattr(self.model, 'model') and isinstance(self.model.model, torch.nn.Sequential):
            return self.model.model[:-1](x)
        return self(x, agg=True, k=1)
