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
    def __init__(self, cfg):
        super().__init__()
        
        # **CRITICAL FIX: Save hyperparameters for PyTorch Lightning**
        self.save_hyperparameters(cfg)
        
        config = cfg
        
        # **FIX: Convert OmegaConf types to native Python types**
        # Get data shape and convert to int
        data_shape = config.data.shape
        if isinstance(data_shape, (list, tuple)) or OmegaConf.is_list(data_shape):
            # If shape is a list/tuple, take first element
            input_dim = int(OmegaConf.to_container(data_shape)[0])
        else:
            # If shape is a single value
            input_dim = int(data_shape)
        
        num_classes = int(config.data.num_classes)
        dropout_p = float(getattr(config.model, "dropout", 0.5))
        
        # Instantiate model with correct signature
        if USE_MLP:
            # MLP signature: dim_in, dim_out, hidden_dims, non_lin, dropout_p
            self.model = FCNet(
                dim_in=input_dim,
                dim_out=num_classes,
                hidden_dims=(512, 256, 128),  # tuple of ints
                non_lin=nn.ReLU,
                dropout_p=dropout_p
            )
        else:
            # Fallback FCNet
            self.model = FCNet(config, num_classes, config.data.shape)
        
        self.k = int(getattr(config.model, "k", 20))
        self.dropout = dropout_p
        
        # **CHANGED: Temperature only for inference, not training**
        self.temperature = float(getattr(config.model, "temperature", 1.0))
        
        # Store config for later use
        self.cfg = cfg
    
    def forward(self, x, agg=True, k=1):
        """
        Forward with MC dropout.
        Temperature scaling ONLY applied during eval mode (not training).
        Forces dropout layers to train mode even during eval.
        """
        # **CRITICAL FIX**: Force all dropout layers to train mode
        def enable_dropout(m):
            if isinstance(m, torch.nn.Dropout):
                m.train()
        
        self.apply(enable_dropout)
        
        # Get number of MC samples (use instance k if not provided)
        if k is None:
            k = self.k
        
        # **CHANGED: Only apply temperature during eval (not training)**
        use_temperature = not self.training and self.temperature != 1.0
        
        if k == 1:
            logits = self.model(x)
            if use_temperature:
                logits = logits / self.temperature
            
            if agg:
                return logits
            else:
                return logits.unsqueeze(1)  # [B,1,C]
        else:
            # MC sampling
            logits_list = []
            for _ in range(k):
                logits = self.model(x)
                if use_temperature:
                    logits = logits / self.temperature
                logits_list.append(logits)
            
            stacked = torch.stack(logits_list, dim=1)  # [B,k,C]
            
            if agg:
                return stacked.mean(dim=1)  # [B,C]
            else:
                return stacked  # [B,k,C]
    
    def get_features(self, x):
        """
        Extract penultimate layer features for diversity computation.
        Returns features before the final classification layer.
        """
        # If model has explicit feature extractor
        if hasattr(self.model, 'get_features'):
            return self.model.get_features(x)
        
        # If model is sequential, exclude last layer
        if hasattr(self.model, 'model') and isinstance(self.model.model, torch.nn.Sequential):
            return self.model.model[:-1](x)
        
        # Fallback: return full forward pass
        return self(x, agg=True, k=1)
