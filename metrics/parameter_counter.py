"""
Real implementation of parameter counting and model size analysis.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict
from ..core.interfaces import ILogger


class ParameterCounter:
    """Real implementation of parameter counting and analysis."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._create_default_logger()
        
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
    
    def count_parameters(self, model: nn.Module) -> Dict[str, int]:
        """
        Count parameters in different model components.
        
        Args:
            model: The model to analyze
            
        Returns:
            Dictionary with parameter counts by component
        """
        self.logger.log_info("Counting model parameters...")
        
        param_counts = {
            'total': 0,
            'text_encoder': 0,
            'transformer': 0,
            'vae': 0,
            'other': 0,
            'trainable': 0,
            'non_trainable': 0
        }
        
        try:
            # Count parameters by component
            for name, param in model.named_parameters():
                param_count = param.numel()
                param_counts['total'] += param_count
                
                if param.requires_grad:
                    param_counts['trainable'] += param_count
                else:
                    param_counts['non_trainable'] += param_count
                
                # Categorize by component
                if 'text_encoder' in name.lower():
                    param_counts['text_encoder'] += param_count
                elif 'transformer' in name.lower() or 'unet' in name.lower():
                    param_counts['transformer'] += param_count
                elif 'vae' in name.lower():
                    param_counts['vae'] += param_count
                else:
                    param_counts['other'] += param_count
            
            # Count buffers (non-parameter tensors)
            buffer_counts = self._count_buffers(model)
            param_counts.update(buffer_counts)
            
            self.logger.log_info(f"Parameter counting completed. Total: {param_counts['total']:,}")
            return param_counts
            
        except Exception as e:
            self.logger.log_error(f"Error counting parameters: {e}")
            return param_counts
    
    def _count_buffers(self, model: nn.Module) -> Dict[str, int]:
        """Count model buffers (non-parameter tensors)."""
        buffer_counts = {
            'total_buffers': 0,
            'text_encoder_buffers': 0,
            'transformer_buffers': 0,
            'vae_buffers': 0,
            'other_buffers': 0
        }
        
        try:
            for name, buffer in model.named_buffers():
                buffer_count = buffer.numel()
                buffer_counts['total_buffers'] += buffer_count
                
                if 'text_encoder' in name.lower():
                    buffer_counts['text_encoder_buffers'] += buffer_count
                elif 'transformer' in name.lower() or 'unet' in name.lower():
                    buffer_counts['transformer_buffers'] += buffer_count
                elif 'vae' in name.lower():
                    buffer_counts['vae_buffers'] += buffer_count
                else:
                    buffer_counts['other_buffers'] += buffer_count
                    
        except Exception as e:
            self.logger.log_warning(f"Error counting buffers: {e}")
        
        return buffer_counts
    
    def analyze_layer_parameters(self, model: nn.Module) -> Dict[str, Dict[str, Any]]:
        """
        Analyze parameters by layer type and structure.
        
        Args:
            model: The model to analyze
            
        Returns:
            Dictionary with detailed layer analysis
        """
        self.logger.log_info("Analyzing layer parameters...")
        
        layer_analysis = defaultdict(lambda: {
            'count': 0,
            'parameters': 0,
            'layers': []
        })
        
        try:
            for name, module in model.named_modules():
                if len(list(module.children())) == 0:  # Leaf modules only
                    layer_type = type(module).__name__
                    param_count = sum(p.numel() for p in module.parameters())
                    
                    layer_analysis[layer_type]['count'] += 1
                    layer_analysis[layer_type]['parameters'] += param_count
                    layer_analysis[layer_type]['layers'].append({
                        'name': name,
                        'parameters': param_count,
                        'shape': [list(p.shape) for p in module.parameters()]
                    })
            
            # Convert defaultdict to regular dict
            layer_analysis = dict(layer_analysis)
            
            self.logger.log_info(f"Layer analysis completed. Found {len(layer_analysis)} layer types")
            return layer_analysis
            
        except Exception as e:
            self.logger.log_error(f"Error analyzing layers: {e}")
            return dict(layer_analysis)
    
    def compute_parameter_reduction(self, original_counts: Dict[str, int], 
                                  pruned_counts: Dict[str, int]) -> Dict[str, float]:
        """
        Compute parameter reduction percentages.
        
        Args:
            original_counts: Original parameter counts
            pruned_counts: Pruned parameter counts
            
        Returns:
            Dictionary with reduction percentages
        """
        reductions = {}
        
        for key in original_counts:
            if key in pruned_counts and original_counts[key] > 0:
                reduction = (original_counts[key] - pruned_counts[key]) / original_counts[key]
                reductions[key] = max(0.0, min(1.0, reduction))  # Clamp between 0 and 1
            else:
                reductions[key] = 0.0
        
        return reductions
    
    def estimate_model_size(self, param_counts: Dict[str, int], 
                          dtype: torch.dtype = torch.float16) -> Dict[str, float]:
        """
        Estimate model size in different units.
        
        Args:
            param_counts: Parameter counts by component
            dtype: Data type for size estimation
            
        Returns:
            Dictionary with size estimates
        """
        # Get bytes per parameter for different dtypes
        dtype_bytes = {
            torch.float32: 4,
            torch.float16: 2,
            torch.bfloat16: 2,
            torch.int8: 1,
            torch.uint8: 1
        }
        
        bytes_per_param = dtype_bytes.get(dtype, 4)  # Default to float32
        
        size_estimates = {}
        
        for component, count in param_counts.items():
            if isinstance(count, int):
                size_bytes = count * bytes_per_param
                size_estimates[component] = {
                    'bytes': size_bytes,
                    'kb': size_bytes / 1024,
                    'mb': size_bytes / (1024 * 1024),
                    'gb': size_bytes / (1024 * 1024 * 1024)
                }
        
        return size_estimates
    
    def get_parameter_distribution(self, model: nn.Module) -> Dict[str, Any]:
        """
        Get detailed parameter distribution analysis.
        
        Args:
            model: The model to analyze
            
        Returns:
            Dictionary with parameter distribution statistics
        """
        self.logger.log_info("Computing parameter distribution...")
        
        distribution = {
            'by_component': {},
            'by_layer_type': {},
            'parameter_shapes': [],
            'memory_layout': {}
        }
        
        try:
            # Analyze by component
            component_params = defaultdict(list)
            layer_type_params = defaultdict(list)
            
            for name, param in model.named_parameters():
                param_count = param.numel()
                param_shape = list(param.shape)
                
                distribution['parameter_shapes'].append({
                    'name': name,
                    'shape': param_shape,
                    'count': param_count
                })
                
                # Group by component
                if 'text_encoder' in name.lower():
                    component_params['text_encoder'].append(param_count)
                elif 'transformer' in name.lower() or 'unet' in name.lower():
                    component_params['transformer'].append(param_count)
                elif 'vae' in name.lower():
                    component_params['vae'].append(param_count)
                else:
                    component_params['other'].append(param_count)
                
                # Group by layer type
                layer_type = name.split('.')[-2] if '.' in name else 'unknown'
                layer_type_params[layer_type].append(param_count)
            
            # Compute statistics for each group
            for component, counts in component_params.items():
                distribution['by_component'][component] = {
                    'total': sum(counts),
                    'mean': sum(counts) / len(counts) if counts else 0,
                    'max': max(counts) if counts else 0,
                    'min': min(counts) if counts else 0,
                    'layers': len(counts)
                }
            
            for layer_type, counts in layer_type_params.items():
                distribution['by_layer_type'][layer_type] = {
                    'total': sum(counts),
                    'mean': sum(counts) / len(counts) if counts else 0,
                    'max': max(counts) if counts else 0,
                    'min': min(counts) if counts else 0,
                    'layers': len(counts)
                }
            
            self.logger.log_info("Parameter distribution analysis completed")
            return distribution
            
        except Exception as e:
            self.logger.log_error(f"Error computing parameter distribution: {e}")
            return distribution
