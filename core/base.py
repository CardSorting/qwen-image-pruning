"""
Base classes for the Qwen-Image pruning system.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union
import logging
from .types import PruningConfig, PruningMetrics, ModelAnalysis, PruningResult
from .interfaces import IPruner, IAnalyzer, ILogger


class BasePruner(IPruner):
    """Base class for pruning implementations."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._create_default_logger()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def _create_default_logger(self) -> ILogger:
        """Create a default logger implementation."""
        class DefaultLogger(ILogger):
            def __init__(self):
                self.logger = logging.getLogger(self.__class__.__name__)
                self.logger.setLevel(logging.INFO)
                
                if not self.logger.handlers:
                    handler = logging.StreamHandler()
                    formatter = logging.Formatter(
                        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                    )
                    handler.setFormatter(formatter)
                    self.logger.addHandler(handler)
            
            def log_info(self, message: str) -> None:
                self.logger.info(message)
            
            def log_warning(self, message: str) -> None:
                self.logger.warning(message)
            
            def log_error(self, message: str) -> None:
                self.logger.error(message)
            
            def log_debug(self, message: str) -> None:
                self.logger.debug(message)
        
        return DefaultLogger()
    
    @abstractmethod
    def prune(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Prune a model according to the given configuration."""
        pass
    
    def can_prune(self, model: torch.nn.Module) -> bool:
        """Check if the model can be pruned by this pruner."""
        try:
            # Basic check: model should have parameters
            return sum(p.numel() for p in model.parameters()) > 0
        except Exception as e:
            self.logger.log_error(f"Error checking if model can be pruned: {e}")
            return False
    
    def get_pruning_info(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Get information about what can be pruned in the model."""
        info = {
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'layers': [],
            'attention_heads': []
        }
        
        # Analyze layers
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                layer_info = {
                    'name': name,
                    'type': type(module).__name__,
                    'parameters': sum(p.numel() for p in module.parameters()),
                    'shape': list(module.weight.shape) if hasattr(module, 'weight') else None
                }
                info['layers'].append(layer_info)
        
        return info
    
    def _validate_config(self, config: PruningConfig) -> List[str]:
        """Validate pruning configuration and return warnings."""
        warnings = []
        
        # Check sparsity values
        if config.text_encoder_sparsity < 0 or config.text_encoder_sparsity > 1:
            warnings.append("Text encoder sparsity should be between 0 and 1")
        
        if config.transformer_sparsity < 0 or config.transformer_sparsity > 1:
            warnings.append("Transformer sparsity should be between 0 and 1")
        
        if config.vae_sparsity < 0 or config.vae_sparsity > 1:
            warnings.append("VAE sparsity should be between 0 and 1")
        
        # Check layer removal indices
        if config.text_encoder_layers_to_remove:
            if any(idx < 0 for idx in config.text_encoder_layers_to_remove):
                warnings.append("Layer indices should be non-negative")
        
        if config.transformer_layers_to_remove:
            if any(idx < 0 for idx in config.transformer_layers_to_remove):
                warnings.append("Layer indices should be non-negative")
        
        # Check memory target
        if config.target_memory_gb <= 0:
            warnings.append("Target memory should be positive")
        
        return warnings
    
    def _cleanup_memory(self) -> None:
        """Clean up memory and free unused resources."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


class BaseAnalyzer(IAnalyzer):
    """Base class for model analysis implementations."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._create_default_logger()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def _create_default_logger(self) -> ILogger:
        """Create a default logger implementation."""
        class DefaultLogger(ILogger):
            def __init__(self):
                self.logger = logging.getLogger(self.__class__.__name__)
                self.logger.setLevel(logging.INFO)
                
                if not self.logger.handlers:
                    handler = logging.StreamHandler()
                    formatter = logging.Formatter(
                        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                    )
                    handler.setFormatter(formatter)
                    self.logger.addHandler(handler)
            
            def log_info(self, message: str) -> None:
                self.logger.info(message)
            
            def log_warning(self, message: str) -> None:
                self.logger.warning(message)
            
            def log_error(self, message: str) -> None:
                self.logger.error(message)
            
            def log_debug(self, message: str) -> None:
                self.logger.debug(message)
        
        return DefaultLogger()
    
    @abstractmethod
    def analyze(self, model: torch.nn.Module) -> ModelAnalysis:
        """Analyze the model structure and compute importance metrics."""
        pass
    
    @abstractmethod
    def compute_layer_importance(self, model: torch.nn.Module) -> Dict[str, float]:
        """Compute importance scores for each layer."""
        pass
    
    @abstractmethod
    def compute_head_importance(self, model: torch.nn.Module) -> Dict[str, List[float]]:
        """Compute importance scores for attention heads."""
        pass
    
    def _compute_weight_magnitude(self, tensor: torch.Tensor) -> float:
        """Compute the magnitude of a weight tensor."""
        return torch.norm(tensor).item()
    
    def _compute_weight_entropy(self, tensor: torch.Tensor) -> float:
        """Compute the entropy of a weight tensor."""
        try:
            # Flatten and normalize
            flat_tensor = tensor.flatten()
            normalized = torch.softmax(flat_tensor, dim=0)
            entropy = -torch.sum(normalized * torch.log(normalized + 1e-8))
            return entropy.item()
        except Exception:
            return 0.0
    
    def _compute_weight_std(self, tensor: torch.Tensor) -> float:
        """Compute the standard deviation of a weight tensor."""
        return torch.std(tensor).item()
    
    def _get_layer_info(self, module: torch.nn.Module) -> Dict[str, Any]:
        """Get information about a layer."""
        info = {
            'type': type(module).__name__,
            'parameters': sum(p.numel() for p in module.parameters()),
            'trainable_parameters': sum(p.numel() for p in module.parameters() if p.requires_grad),
            'weight_shape': None,
            'bias_shape': None
        }
        
        if hasattr(module, 'weight') and module.weight is not None:
            info['weight_shape'] = list(module.weight.shape)
        
        if hasattr(module, 'bias') and module.bias is not None:
            info['bias_shape'] = list(module.bias.shape)
        
        return info
