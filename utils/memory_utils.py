"""
Memory utilities for Qwen-Image pruning system.
Provides memory monitoring and management functions.
"""

import torch
import psutil
import gc
from typing import Dict, List, Optional, Any
from ..core.interfaces import IMemoryManager, ILogger


class MemoryUtils(IMemoryManager):
    """Utility class for memory management operations."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._create_default_logger()
        self.initial_memory = self.get_memory_usage()
    
    def _create_default_logger(self) -> ILogger:
        """Create a default logger implementation."""
        class DefaultLogger(ILogger):
            def __init__(self):
                import logging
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
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage in GB."""
        memory_info = {
            'cpu_gb': psutil.Process().memory_info().rss / 1024**3,
            'gpu_allocated_gb': 0.0,
            'gpu_reserved_gb': 0.0,
            'gpu_total_gb': 0.0
        }
        
        if torch.cuda.is_available():
            memory_info['gpu_allocated_gb'] = torch.cuda.memory_allocated() / 1024**3
            memory_info['gpu_reserved_gb'] = torch.cuda.memory_reserved() / 1024**3
            memory_info['gpu_total_gb'] = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        return memory_info
    
    def cleanup_memory(self) -> None:
        """Clean up memory and free unused resources."""
        # Python garbage collection
        gc.collect()
        
        # CUDA memory cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        self.logger.log_debug("Memory cleanup completed")
    
    def estimate_model_memory(self, model: torch.nn.Module) -> float:
        """Estimate memory usage of a model in GB."""
        total_params = sum(p.numel() for p in model.parameters())
        
        # Estimate memory usage (assuming float16)
        memory_gb = total_params * 2 / (1024**3)  # 2 bytes per float16 parameter
        
        # Add overhead for activations and gradients (rough estimate)
        memory_gb *= 1.5  # 50% overhead
        
        return memory_gb
    
    def get_memory_peak(self) -> float:
        """Get peak memory usage since initialization."""
        current_memory = self.get_memory_usage()
        peak_memory = max(
            current_memory['cpu_gb'] + current_memory['gpu_allocated_gb'],
            self.initial_memory['cpu_gb'] + self.initial_memory['gpu_allocated_gb']
        )
        return peak_memory
    
    def print_memory_usage(self, stage: str = ""):
        """Print current memory usage."""
        memory = self.get_memory_usage()
        
        self.logger.log_info(f"Memory Usage {stage}:")
        self.logger.log_info(f"  CPU: {memory['cpu_gb']:.2f} GB")
        
        if torch.cuda.is_available():
            self.logger.log_info(f"  GPU Allocated: {memory['gpu_allocated_gb']:.2f} GB")
            self.logger.log_info(f"  GPU Reserved: {memory['gpu_reserved_gb']:.2f} GB")
            self.logger.log_info(f"  GPU Total: {memory['gpu_total_gb']:.2f} GB")
            self.logger.log_info(f"  GPU Utilization: {(memory['gpu_allocated_gb'] / memory['gpu_total_gb']) * 100:.1f}%")
    
    def check_memory_availability(self, required_memory_gb: float) -> bool:
        """Check if sufficient memory is available."""
        memory = self.get_memory_usage()
        available_memory = memory['gpu_total_gb'] - memory['gpu_allocated_gb']
        
        return available_memory >= required_memory_gb
    
    def get_memory_recommendations(self, model_memory_gb: float) -> Dict[str, Any]:
        """Get memory recommendations for running a model."""
        memory = self.get_memory_usage()
        gpu_memory = memory['gpu_total_gb']
        
        recommendations = {
            'can_run': model_memory_gb <= gpu_memory * 0.8,  # 80% of GPU memory
            'recommended_memory_gb': model_memory_gb * 1.2,  # 20% overhead
            'current_gpu_memory_gb': gpu_memory,
            'suggestions': []
        }
        
        if not recommendations['can_run']:
            if model_memory_gb > gpu_memory:
                recommendations['suggestions'].append("Model too large for current GPU")
                recommendations['suggestions'].append("Consider using CPU offloading")
                recommendations['suggestions'].append("Consider model pruning")
            else:
                recommendations['suggestions'].append("Close other applications")
                recommendations['suggestions'].append("Use memory optimization techniques")
        
        return recommendations
    
    def monitor_memory_usage(self, duration_seconds: int = 60) -> List[Dict[str, float]]:
        """Monitor memory usage over time."""
        import time
        
        memory_history = []
        start_time = time.time()
        
        while time.time() - start_time < duration_seconds:
            memory = self.get_memory_usage()
            memory['timestamp'] = time.time() - start_time
            memory_history.append(memory)
            time.sleep(1)  # Sample every second
        
        return memory_history
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get comprehensive memory statistics."""
        memory = self.get_memory_usage()
        
        stats = {
            'current_usage': memory,
            'peak_usage_gb': self.get_memory_peak(),
            'memory_efficiency': 0.0,
            'recommendations': []
        }
        
        # Calculate memory efficiency
        if torch.cuda.is_available():
            stats['memory_efficiency'] = (memory['gpu_allocated_gb'] / memory['gpu_total_gb']) * 100
        
        # Generate recommendations
        if stats['memory_efficiency'] > 90:
            stats['recommendations'].append("High memory usage - consider cleanup")
        elif stats['memory_efficiency'] < 50:
            stats['recommendations'].append("Low memory usage - can load larger models")
        
        return stats
