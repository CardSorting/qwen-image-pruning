"""
Importance Computer

Specialized module for computing layer and attention head importance using multiple metrics.
Handles weight magnitude, gradient-based, and activation-based importance computation.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from ...core.interfaces import ILogger


class ImportanceComputer:
    """Computes importance scores for layers and attention heads using multiple metrics."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._get_default_logger()
        self._cache = {}
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def compute_layer_importance(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, List[float]]:
        """Compute advanced importance scores for each layer using multiple metrics."""
        importance = {
            'text_encoder': [],
            'transformer': [],
            'vae_encoder': [],
            'vae_decoder': []
        }
        
        # Text encoder layer importance
        if hasattr(model, 'text_encoder') and hasattr(model.text_encoder, 'model'):
            if hasattr(model.text_encoder.model, 'layers'):
                for i, layer in enumerate(model.text_encoder.model.layers):
                    layer_importance = self.compute_single_layer_importance(layer, sample_data)
                    importance['text_encoder'].append(layer_importance)
        
        # Transformer layer importance
        if hasattr(model, 'transformer') and hasattr(model.transformer, 'transformer_blocks'):
            for i, block in enumerate(model.transformer.transformer_blocks):
                block_importance = self.compute_single_layer_importance(block, sample_data)
                importance['transformer'].append(block_importance)
        
        # VAE importance
        if hasattr(model, 'vae'):
            if hasattr(model.vae, 'encoder'):
                for i, layer in enumerate(model.vae.encoder.children()):
                    layer_importance = self.compute_single_layer_importance(layer, sample_data)
                    importance['vae_encoder'].append(layer_importance)
            
            if hasattr(model.vae, 'decoder'):
                for i, layer in enumerate(model.vae.decoder.children()):
                    layer_importance = self.compute_single_layer_importance(layer, sample_data)
                    importance['vae_decoder'].append(layer_importance)
        
        return importance
    
    def compute_single_layer_importance(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute advanced importance of a single layer using multiple metrics."""
        try:
            # Collect all parameters
            params = list(layer.parameters())
            if not params:
                return 1.0
            
            # Compute multiple importance metrics
            weight_norms = [self._compute_weight_magnitude(p) for p in params if p.requires_grad]
            weight_means = [torch.mean(torch.abs(p)).item() for p in params if p.requires_grad]
            weight_stds = [torch.std(p).item() for p in params if p.requires_grad]
            
            # Compute gradient-based importance if available
            gradient_importance = self._compute_gradient_importance(layer, sample_data)
            
            # Compute activation-based importance if available
            activation_importance = self._compute_activation_importance(layer, sample_data)
            
            # Combine metrics with weights
            norm_importance = sum(weight_norms) / len(weight_norms) if weight_norms else 0
            mean_importance = sum(weight_means) / len(weight_means) if weight_means else 0
            std_importance = sum(weight_stds) / len(weight_stds) if weight_stds else 0
            
            # Weighted combination including gradient and activation metrics
            total_importance = (
                norm_importance * 0.25 + 
                mean_importance * 0.15 + 
                std_importance * 0.1 + 
                gradient_importance * 0.25 + 
                activation_importance * 0.25
            )
            return total_importance
        except Exception as e:
            self.logger.log_warning(f"Error computing layer importance: {e}")
            return 1.0
    
    def compute_head_importance(self, layer, num_heads: int, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> List[float]:
        """Compute importance scores for attention heads using multiple metrics."""
        head_importance = []
        
        # Try to access attention module
        attention_module = self._get_attention_module(layer)
        if attention_module is None:
            return [1.0] * num_heads
        
        # Get Q, K, V projections
        q_proj, k_proj, v_proj = self._get_attention_projections(attention_module)
        if q_proj is None or k_proj is None or v_proj is None:
            return [1.0] * num_heads
        
        # Compute head importance using multiple metrics
        q_weight = q_proj.weight
        k_weight = k_proj.weight
        v_weight = v_proj.weight
        
        head_dim = q_weight.shape[0] // num_heads
        
        for head_idx in range(num_heads):
            start_idx = head_idx * head_dim
            end_idx = (head_idx + 1) * head_dim
            
            # Weight magnitude importance
            q_mag = self._compute_weight_magnitude(q_weight[start_idx:end_idx])
            k_mag = self._compute_weight_magnitude(k_weight[start_idx:end_idx])
            v_mag = self._compute_weight_magnitude(v_weight[start_idx:end_idx])
            
            # Gradient importance (if available)
            q_grad_mag = self._compute_gradient_magnitude(q_proj.weight.grad, start_idx, end_idx)
            k_grad_mag = self._compute_gradient_magnitude(k_proj.weight.grad, start_idx, end_idx)
            v_grad_mag = self._compute_gradient_magnitude(v_proj.weight.grad, start_idx, end_idx)
            
            # Combine metrics
            weight_importance = (q_mag + k_mag + v_mag) / 3.0
            gradient_importance = (q_grad_mag + k_grad_mag + v_grad_mag) / 3.0
            
            # Weighted combination
            total_importance = weight_importance * 0.7 + gradient_importance * 0.3
            head_importance.append(total_importance)
        
        return head_importance
    
    def _compute_weight_magnitude(self, param: torch.Tensor) -> float:
        """Compute weight magnitude using L2 norm."""
        try:
            return torch.norm(param).item()
        except Exception:
            return 0.0
    
    def _compute_gradient_magnitude(self, grad: Optional[torch.Tensor], start_idx: int, end_idx: int) -> float:
        """Compute gradient magnitude for a specific slice."""
        try:
            if grad is None:
                return 0.0
            return torch.norm(grad[start_idx:end_idx]).item()
        except Exception:
            return 0.0
    
    def _compute_gradient_importance(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute gradient-based importance for a layer using actual gradient computation."""
        try:
            if sample_data is None:
                return 1.0
            
            # Enable gradient computation
            layer.train()
            original_grad_state = {}
            for param in layer.parameters():
                original_grad_state[param] = param.requires_grad
                param.requires_grad = True
            
            try:
                # Zero gradients
                for param in layer.parameters():
                    if param.grad is not None:
                        param.grad.zero_()
                
                # Forward pass with sample data
                if 'input_ids' in sample_data:
                    # Text encoder input
                    input_ids = sample_data['input_ids'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(input_ids)
                    else:
                        return 1.0
                elif 'hidden_states' in sample_data:
                    # Transformer input
                    hidden_states = sample_data['hidden_states'].to(self._device)
                    if hasattr(layer, 'forward'):
                        output = layer(hidden_states)
                    else:
                        return 1.0
                else:
                    # Fallback to dummy input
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
                    
            finally:
                # Restore original gradient state
                for param, requires_grad in original_grad_state.items():
                    param.requires_grad = requires_grad
                layer.eval()
                
        except Exception as e:
            self.logger.log_warning(f"Error computing gradient importance: {e}")
            return 1.0
    
    def _compute_activation_importance(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute activation-based importance for a layer using actual activation analysis."""
        try:
            if sample_data is None:
                return 1.0
            
            # Capture activations using hooks
            activations = []
            
            def activation_hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    activations.append(output.detach())
                elif isinstance(output, tuple):
                    activations.append(output[0].detach())
            
            # Register hook
            hook = layer.register_forward_hook(activation_hook)
            
            try:
                # Forward pass with sample data
                with torch.no_grad():
                    if 'input_ids' in sample_data:
                        input_ids = sample_data['input_ids'].to(self._device)
                        if hasattr(layer, 'forward'):
                            _ = layer(input_ids)
                    elif 'hidden_states' in sample_data:
                        hidden_states = sample_data['hidden_states'].to(self._device)
                        if hasattr(layer, 'forward'):
                            _ = layer(hidden_states)
                    else:
                        dummy_input = torch.randn(1, 512, device=self._device)
                        if hasattr(layer, 'forward'):
                            _ = layer(dummy_input)
                
                if not activations:
                    return 1.0
                
                # Compute activation importance metrics
                all_activations = torch.cat([act.flatten() for act in activations])
                
                # Activation variance (higher variance = more important)
                activation_variance = torch.var(all_activations).item()
                
                # Activation magnitude (higher magnitude = more important)
                activation_magnitude = torch.mean(torch.abs(all_activations)).item()
                
                # Activation sparsity (lower sparsity = more important)
                threshold = 1e-6
                sparsity = (torch.abs(all_activations) < threshold).float().mean().item()
                sparsity_importance = 1.0 - sparsity
                
                # Activation entropy (higher entropy = more diverse = more important)
                activations_normalized = torch.softmax(all_activations, dim=0)
                entropy = -torch.sum(activations_normalized * torch.log(activations_normalized + 1e-8))
                activation_entropy = entropy.item()
                
                # Combine metrics with weights
                total_importance = (
                    activation_variance * 0.3 +
                    activation_magnitude * 0.3 +
                    sparsity_importance * 0.2 +
                    activation_entropy * 0.2
                )
                
                return min(10.0, max(0.1, total_importance))  # Clamp to reasonable range
                
            finally:
                hook.remove()
                
        except Exception as e:
            self.logger.log_warning(f"Error computing activation importance: {e}")
            return 1.0
    
    def _get_attention_module(self, layer):
        """Get attention module from a layer."""
        if hasattr(layer, 'self_attn'):
            return layer.self_attn
        elif hasattr(layer, 'attn1'):
            return layer.attn1
        return None
    
    def _get_attention_projections(self, attention_module):
        """Get Q, K, V projections from attention module."""
        q_proj = getattr(attention_module, 'q_proj', None) or getattr(attention_module, 'to_q', None)
        k_proj = getattr(attention_module, 'k_proj', None) or getattr(attention_module, 'to_k', None)
        v_proj = getattr(attention_module, 'v_proj', None) or getattr(attention_module, 'to_v', None)
        return q_proj, k_proj, v_proj
    
    def clear_cache(self):
        """Clear importance computation cache."""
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
