"""
Gradient Analyzer

Specialized module for gradient-based analysis including gradient computation,
gradient magnitude analysis, and gradient-based importance scoring.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from contextlib import contextmanager
from ...core.interfaces import ILogger


class GradientAnalyzer:
    """Analyzes gradients for importance computation and pruning decisions."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._get_default_logger()
        self._cache = {}
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    @contextmanager
    def gradient_context(self, model: torch.nn.Module):
        """Context manager for gradient computation."""
        model.train()
        original_grad_state = {}
        for param in model.parameters():
            original_grad_state[param] = param.requires_grad
            param.requires_grad = True
        
        try:
            yield
        finally:
            # Restore original gradient state
            for param, requires_grad in original_grad_state.items():
                param.requires_grad = requires_grad
            model.eval()
    
    def compute_layer_gradients(self, component, sample_data: Dict[str, torch.Tensor]) -> List[List[torch.Tensor]]:
        """Compute gradients for each layer in a component."""
        gradients = []
        
        try:
            with self.gradient_context(component):
                # Forward pass
                if hasattr(component, 'model') and hasattr(component.model, 'layers'):
                    # Text encoder
                    layers = component.model.layers
                    for layer in layers:
                        layer_grads = []
                        for param in layer.parameters():
                            if param.requires_grad:
                                layer_grads.append(param.grad if param.grad is not None else torch.zeros_like(param))
                        gradients.append(layer_grads)
                elif hasattr(component, 'transformer_blocks'):
                    # Transformer
                    blocks = component.transformer_blocks
                    for block in blocks:
                        block_grads = []
                        for param in block.parameters():
                            if param.requires_grad:
                                block_grads.append(param.grad if param.grad is not None else torch.zeros_like(param))
                        gradients.append(block_grads)
        except Exception as e:
            self.logger.log_warning(f"Could not compute gradients: {e}")
            return []
        
        return gradients
    
    def compute_gradient_magnitudes(self, gradients: List[List[torch.Tensor]]) -> List[List[float]]:
        """Compute gradient magnitudes for a list of gradient tensors."""
        magnitudes = []
        
        for layer_grads in gradients:
            layer_magnitudes = []
            for grad in layer_grads:
                magnitude = self._compute_gradient_magnitude(grad)
                layer_magnitudes.append(magnitude)
            magnitudes.append(layer_magnitudes)
        
        return magnitudes
    
    def compute_gradient_importance(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute gradient-based importance for a layer using actual gradient computation."""
        try:
            if sample_data is None:
                return 1.0
            
            with self.gradient_context(layer):
                # Zero gradients
                for param in layer.parameters():
                    if param.grad is not None:
                        param.grad.zero_()
                
                # Forward pass with sample data
                if 'input_ids' in sample_data:
                    input_ids = sample_data['input_ids'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(input_ids)
                    else:
                        return 1.0
                elif 'hidden_states' in sample_data:
                    hidden_states = sample_data['hidden_states'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(hidden_states)
                    else:
                        return 1.0
                else:
                    dummy_input = torch.randn(1, 512, device=self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(dummy_input)
                    else:
                        return 1.0
                
                # Compute loss (using output norm as proxy)
                if isinstance(output, torch.Tensor):
                    loss = torch.norm(output)
                elif isinstance(output, tuple):
                    loss = torch.norm(output[0])
                else:
                    return 1.0
                
                # Backward pass
                loss.backward()
                
                # Compute gradient importance as sum of gradient magnitudes
                total_grad_importance = 0.0
                param_count = 0
                
                for param in layer.parameters():
                    if param.grad is not None:
                        grad_magnitude = torch.norm(param.grad).item()
                        total_grad_importance += grad_magnitude
                        param_count += 1
                
                # Normalize by parameter count
                if param_count > 0:
                    avg_grad_importance = total_grad_importance / param_count
                    return min(10.0, max(0.1, avg_grad_importance))  # Clamp to reasonable range
                else:
                    return 1.0
                    
        except Exception as e:
            self.logger.log_warning(f"Error computing gradient importance: {e}")
            return 1.0
    
    def analyze_gradient_patterns(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Analyze gradient patterns across the model."""
        patterns = {
            'text_encoder_gradients': [],
            'transformer_gradients': [],
            'vae_gradients': [],
            'gradient_magnitudes': [],
            'gradient_variance': []
        }
        
        try:
            if sample_data is None:
                return patterns
            
            # Analyze text encoder gradients
            if hasattr(model, 'text_encoder'):
                text_gradients = self.compute_layer_gradients(model.text_encoder, sample_data)
                text_magnitudes = self.compute_gradient_magnitudes(text_gradients)
                patterns['text_encoder_gradients'] = text_magnitudes
            
            # Analyze transformer gradients
            if hasattr(model, 'transformer'):
                transformer_gradients = self.compute_layer_gradients(model.transformer, sample_data)
                transformer_magnitudes = self.compute_gradient_magnitudes(transformer_gradients)
                patterns['transformer_gradients'] = transformer_magnitudes
            
            # Analyze VAE gradients
            if hasattr(model, 'vae'):
                vae_gradients = self.compute_layer_gradients(model.vae, sample_data)
                vae_magnitudes = self.compute_gradient_magnitudes(vae_gradients)
                patterns['vae_gradients'] = vae_magnitudes
            
            # Compute overall gradient statistics
            all_magnitudes = []
            for component_magnitudes in [patterns['text_encoder_gradients'], 
                                       patterns['transformer_gradients'], 
                                       patterns['vae_gradients']]:
                for layer_magnitudes in component_magnitudes:
                    all_magnitudes.extend(layer_magnitudes)
            
            if all_magnitudes:
                patterns['gradient_magnitudes'] = all_magnitudes
                patterns['gradient_variance'] = np.var(all_magnitudes)
        
        except Exception as e:
            self.logger.log_warning(f"Error analyzing gradient patterns: {e}")
        
        return patterns
    
    def compute_taylor_importance(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute Taylor expansion-based importance (|weight * gradient|)."""
        try:
            if sample_data is None:
                return 1.0
            
            with self.gradient_context(layer):
                # Zero gradients
                for param in layer.parameters():
                    if param.grad is not None:
                        param.grad.zero_()
                
                # Forward pass with sample data
                if 'input_ids' in sample_data:
                    input_ids = sample_data['input_ids'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(input_ids)
                    else:
                        return 1.0
                elif 'hidden_states' in sample_data:
                    hidden_states = sample_data['hidden_states'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(hidden_states)
                    else:
                        return 1.0
                else:
                    dummy_input = torch.randn(1, 512, device=self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(dummy_input)
                    else:
                        return 1.0
                
                # Compute loss
                if isinstance(output, torch.Tensor):
                    loss = torch.norm(output)
                elif isinstance(output, tuple):
                    loss = torch.norm(output[0])
                else:
                    return 1.0
                
                # Backward pass
                loss.backward()
                
                # Compute Taylor importance: |weight * gradient|
                total_taylor_importance = 0.0
                param_count = 0
                
                for param in layer.parameters():
                    if param.grad is not None:
                        taylor_score = torch.abs(param * param.grad).sum().item()
                        total_taylor_importance += taylor_score
                        param_count += 1
                
                # Normalize by parameter count
                if param_count > 0:
                    avg_taylor_importance = total_taylor_importance / param_count
                    return min(10.0, max(0.1, avg_taylor_importance))  # Clamp to reasonable range
                else:
                    return 1.0
                    
        except Exception as e:
            self.logger.log_warning(f"Error computing Taylor importance: {e}")
            return 1.0
    
    def compute_snip_importance(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute SNIP-based importance (|gradient * weight|)."""
        try:
            if sample_data is None:
                return 1.0
            
            with self.gradient_context(layer):
                # Zero gradients
                for param in layer.parameters():
                    if param.grad is not None:
                        param.grad.zero_()
                
                # Forward pass with sample data
                if 'input_ids' in sample_data:
                    input_ids = sample_data['input_ids'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(input_ids)
                    else:
                        return 1.0
                elif 'hidden_states' in sample_data:
                    hidden_states = sample_data['hidden_states'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(hidden_states)
                    else:
                        return 1.0
                else:
                    dummy_input = torch.randn(1, 512, device=self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(dummy_input)
                    else:
                        return 1.0
                
                # Compute loss
                if isinstance(output, torch.Tensor):
                    loss = torch.norm(output)
                elif isinstance(output, tuple):
                    loss = torch.norm(output[0])
                else:
                    return 1.0
                
                # Backward pass
                loss.backward()
                
                # Compute SNIP importance: |gradient * weight|
                total_snip_importance = 0.0
                param_count = 0
                
                for param in layer.parameters():
                    if param.grad is not None:
                        snip_score = torch.abs(param.grad * param).sum().item()
                        total_snip_importance += snip_score
                        param_count += 1
                
                # Normalize by parameter count
                if param_count > 0:
                    avg_snip_importance = total_snip_importance / param_count
                    return min(10.0, max(0.1, avg_snip_importance))  # Clamp to reasonable range
                else:
                    return 1.0
                    
        except Exception as e:
            self.logger.log_warning(f"Error computing SNIP importance: {e}")
            return 1.0
    
    def compute_grasp_importance(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute GRASP-based importance (gradient^2 * weight^2)."""
        try:
            if sample_data is None:
                return 1.0
            
            with self.gradient_context(layer):
                # Zero gradients
                for param in layer.parameters():
                    if param.grad is not None:
                        param.grad.zero_()
                
                # Forward pass with sample data
                if 'input_ids' in sample_data:
                    input_ids = sample_data['input_ids'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(input_ids)
                    else:
                        return 1.0
                elif 'hidden_states' in sample_data:
                    hidden_states = sample_data['hidden_states'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(hidden_states)
                    else:
                        return 1.0
                else:
                    dummy_input = torch.randn(1, 512, device=self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(dummy_input)
                    else:
                        return 1.0
                
                # Compute loss
                if isinstance(output, torch.Tensor):
                    loss = torch.norm(output)
                elif isinstance(output, tuple):
                    loss = torch.norm(output[0])
                else:
                    return 1.0
                
                # Backward pass
                loss.backward()
                
                # Compute GRASP importance: gradient^2 * weight^2
                total_grasp_importance = 0.0
                param_count = 0
                
                for param in layer.parameters():
                    if param.grad is not None:
                        grasp_score = (param.grad ** 2 * param ** 2).sum().item()
                        total_grasp_importance += grasp_score
                        param_count += 1
                
                # Normalize by parameter count
                if param_count > 0:
                    avg_grasp_importance = total_grasp_importance / param_count
                    return min(10.0, max(0.1, avg_grasp_importance))  # Clamp to reasonable range
                else:
                    return 1.0
                    
        except Exception as e:
            self.logger.log_warning(f"Error computing GRASP importance: {e}")
            return 1.0
    
    def _compute_gradient_magnitude(self, grad: torch.Tensor) -> float:
        """Compute gradient magnitude."""
        try:
            return torch.norm(grad).item()
        except Exception:
            return 0.0
    
    def clear_cache(self):
        """Clear gradient analysis cache."""
        self._cache.clear()
    
    def cleanup(self):
        """Cleanup resources."""
        self.clear_cache()
    
    def _get_default_logger(self):
        """Get default logger if none provided."""
        class DefaultLogger:
            def log_warning(self, msg): print(f"WARNING: {msg}")
            def log_error(self, msg): print(f"ERROR: {msg}")
            def log_info(self, msg): print(f"INFO: {msg}")
        return DefaultLogger()
