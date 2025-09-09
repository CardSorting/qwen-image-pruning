"""
Interfaces and abstract base classes for the Qwen-Image pruning system.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union
import torch
from .types import PruningConfig, PruningMetrics, ModelAnalysis, PruningResult


class IPruner(ABC):
    """Interface for pruning implementations."""
    
    @abstractmethod
    def prune(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Prune a model according to the given configuration."""
        pass
    
    @abstractmethod
    def can_prune(self, model: torch.nn.Module) -> bool:
        """Check if the model can be pruned by this pruner."""
        pass
    
    @abstractmethod
    def get_pruning_info(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Get information about what can be pruned in the model."""
        pass


class IAnalyzer(ABC):
    """Interface for model analysis implementations."""
    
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


class IConfigManager(ABC):
    """Interface for configuration management."""
    
    @abstractmethod
    def get_config(self, name: str) -> Optional[PruningConfig]:
        """Get a configuration by name."""
        pass
    
    @abstractmethod
    def save_config(self, name: str, config: PruningConfig) -> bool:
        """Save a configuration with the given name."""
        pass
    
    @abstractmethod
    def list_configs(self) -> List[str]:
        """List all available configuration names."""
        pass
    
    @abstractmethod
    def delete_config(self, name: str) -> bool:
        """Delete a configuration by name."""
        pass


class IEvaluator(ABC):
    """Interface for model evaluation."""
    
    @abstractmethod
    def evaluate(self, model: torch.nn.Module, test_data: Any) -> PruningMetrics:
        """Evaluate a model and return metrics."""
        pass
    
    @abstractmethod
    def compare_models(self, original: torch.nn.Module, pruned: torch.nn.Module) -> Dict[str, float]:
        """Compare original and pruned models."""
        pass


class IOptimizer(ABC):
    """Interface for optimization strategies."""
    
    @abstractmethod
    def optimize_config(self, target_memory: float, current_memory: float) -> PruningConfig:
        """Optimize pruning configuration for target memory."""
        pass
    
    @abstractmethod
    def suggest_pruning_strategy(self, model_analysis: ModelAnalysis) -> PruningConfig:
        """Suggest pruning strategy based on model analysis."""
        pass


class IProgressTracker(ABC):
    """Interface for tracking pruning progress."""
    
    @abstractmethod
    def start_pruning(self, total_steps: int) -> None:
        """Start tracking pruning progress."""
        pass
    
    @abstractmethod
    def update_progress(self, step: int, message: str) -> None:
        """Update progress with current step and message."""
        pass
    
    @abstractmethod
    def finish_pruning(self, success: bool, metrics: Optional[PruningMetrics] = None) -> None:
        """Finish tracking and record final results."""
        pass


class ILogger(ABC):
    """Interface for logging operations."""
    
    @abstractmethod
    def log_info(self, message: str) -> None:
        """Log an info message."""
        pass
    
    @abstractmethod
    def log_warning(self, message: str) -> None:
        """Log a warning message."""
        pass
    
    @abstractmethod
    def log_error(self, message: str) -> None:
        """Log an error message."""
        pass
    
    @abstractmethod
    def log_debug(self, message: str) -> None:
        """Log a debug message."""
        pass


class IModelLoader(ABC):
    """Interface for model loading operations."""
    
    @abstractmethod
    def load_model(self, path: str) -> torch.nn.Module:
        """Load a model from the given path."""
        pass
    
    @abstractmethod
    def save_model(self, model: torch.nn.Module, path: str) -> bool:
        """Save a model to the given path."""
        pass
    
    @abstractmethod
    def get_model_info(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Get information about the model."""
        pass


class IMemoryManager(ABC):
    """Interface for memory management operations."""
    
    @abstractmethod
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics."""
        pass
    
    @abstractmethod
    def cleanup_memory(self) -> None:
        """Clean up memory and free unused resources."""
        pass
    
    @abstractmethod
    def estimate_model_memory(self, model: torch.nn.Module) -> float:
        """Estimate memory usage of a model."""
        pass
