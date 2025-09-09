"""
Activation Analyzer

Specialized module for activation pattern analysis including activation variance,
activation distribution analysis, and activation-based importance computation.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from ...core.interfaces import ILogger


class ActivationAnalyzer:
    """Analyzes activation patterns for importance computation and pruning decisions."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._get_default_logger()
        self._cache = {}
        self._hooks = []
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def analyze_layer_activations(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
        """Analyze activation patterns for a single layer."""
        try:
            if sample_data is None:
                return self._get_default_activation_metrics()
            
            # Capture activations using hooks
            activations = self._capture_activations(layer, sample_data)
            
            if not activations:
                return self._get_default_activation_metrics()
            
            # Compute activation metrics
            variance = self._compute_activation_variance(activations)
            mean_activation = self._compute_mean_activation(activations)
            sparsity = self._compute_activation_sparsity(activations)
            distribution_entropy = self._compute_activation_entropy(activations)
            
            return {
                'variance': variance,
                'mean': mean_activation,
                'sparsity': sparsity,
                'entropy': distribution_entropy
            }
        except Exception as e:
            self.logger.log_warning(f"Error analyzing layer activations: {e}")
            return self._get_default_activation_metrics()
    
    def analyze_activation_patterns(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, List[float]]:
        """Analyze activation patterns across the model."""
        patterns = {
            'text_encoder_activations': [],
            'transformer_activations': [],
            'vae_activations': [],
            'activation_variance': [],
            'activation_sparsity': [],
            'activation_entropy': []
        }
        
        try:
            if sample_data is None:
                return patterns
            
            # Analyze text encoder activations
            if hasattr(model, 'text_encoder') and hasattr(model.text_encoder, 'model'):
                if hasattr(model.text_encoder.model, 'layers'):
                    for layer in model.text_encoder.model.layers:
                        activation_analysis = self.analyze_layer_activations(layer, sample_data)
                        patterns['text_encoder_activations'].append(activation_analysis)
                        patterns['activation_variance'].append(activation_analysis['variance'])
                        patterns['activation_sparsity'].append(activation_analysis['sparsity'])
                        patterns['activation_entropy'].append(activation_analysis['entropy'])
            
            # Analyze transformer activations
            if hasattr(model, 'transformer') and hasattr(model.transformer, 'transformer_blocks'):
                for block in model.transformer.transformer_blocks:
                    activation_analysis = self.analyze_layer_activations(block, sample_data)
                    patterns['transformer_activations'].append(activation_analysis)
                    patterns['activation_variance'].append(activation_analysis['variance'])
                    patterns['activation_sparsity'].append(activation_analysis['sparsity'])
                    patterns['activation_entropy'].append(activation_analysis['entropy'])
            
            # Analyze VAE activations
            if hasattr(model, 'vae'):
                if hasattr(model.vae, 'encoder'):
                    for layer in model.vae.encoder.children():
                        activation_analysis = self.analyze_layer_activations(layer, sample_data)
                        patterns['vae_activations'].append(activation_analysis)
                        patterns['activation_variance'].append(activation_analysis['variance'])
                        patterns['activation_sparsity'].append(activation_analysis['sparsity'])
                        patterns['activation_entropy'].append(activation_analysis['entropy'])
                
                if hasattr(model.vae, 'decoder'):
                    for layer in model.vae.decoder.children():
                        activation_analysis = self.analyze_layer_activations(layer, sample_data)
                        patterns['vae_activations'].append(activation_analysis)
                        patterns['activation_variance'].append(activation_analysis['variance'])
                        patterns['activation_sparsity'].append(activation_analysis['sparsity'])
                        patterns['activation_entropy'].append(activation_analysis['entropy'])
        
        except Exception as e:
            self.logger.log_warning(f"Error analyzing activation patterns: {e}")
        
        return patterns
    
    def compute_activation_importance(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute activation-based importance for a layer."""
        try:
            if sample_data is None:
                return 1.0
            
            activation_analysis = self.analyze_layer_activations(layer, sample_data)
            
            # Combine activation metrics for importance
            variance_importance = activation_analysis['variance']
            sparsity_importance = 1.0 - activation_analysis['sparsity']  # Higher sparsity = lower importance
            entropy_importance = activation_analysis['entropy']
            
            # Weighted combination
            total_importance = (
                variance_importance * 0.4 + 
                sparsity_importance * 0.3 + 
                entropy_importance * 0.3
            )
            
            return total_importance
        except Exception as e:
            self.logger.log_warning(f"Error computing activation importance: {e}")
            return 1.0
    
    def _capture_activations(self, layer, sample_data: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
        """Capture activations from a layer using forward hooks."""
        activations = []
        
        def hook_fn(module, input, output):
            if isinstance(output, torch.Tensor):
                activations.append(output.detach())
        
        try:
            hook = layer.register_forward_hook(hook_fn)
            self._hooks.append(hook)
            
            # Forward pass with sample data
            with torch.no_grad():
                if hasattr(layer, 'forward'):
                    # This is a simplified forward pass - in practice, you'd need proper input
                    dummy_input = torch.randn(1, 512, device=self._device)  # Simplified
                    _ = layer(dummy_input)
            
            return activations
        except Exception as e:
            self.logger.log_warning(f"Error capturing activations: {e}")
            return []
    
    def _compute_activation_variance(self, activations: List[torch.Tensor]) -> float:
        """Compute activation variance."""
        try:
            if not activations:
                return 1.0
            
            # Compute variance across all activations
            all_activations = torch.cat([act.flatten() for act in activations])
            variance = torch.var(all_activations).item()
            return variance
        except Exception:
            return 1.0
    
    def _compute_mean_activation(self, activations: List[torch.Tensor]) -> float:
        """Compute mean activation."""
        try:
            if not activations:
                return 0.0
            
            # Compute mean across all activations
            all_activations = torch.cat([act.flatten() for act in activations])
            mean = torch.mean(all_activations).item()
            return mean
        except Exception:
            return 0.0
    
    def _compute_activation_sparsity(self, activations: List[torch.Tensor]) -> float:
        """Compute activation sparsity (fraction of near-zero activations)."""
        try:
            if not activations:
                return 0.0
            
            # Compute sparsity across all activations
            all_activations = torch.cat([act.flatten() for act in activations])
            threshold = 1e-6
            sparsity = (torch.abs(all_activations) < threshold).float().mean().item()
            return sparsity
        except Exception:
            return 0.0
    
    def _compute_activation_entropy(self, activations: List[torch.Tensor]) -> float:
        """Compute activation distribution entropy."""
        try:
            if not activations:
                return 1.0
            
            # Compute entropy of activation distribution
            all_activations = torch.cat([act.flatten() for act in activations])
            # Normalize to probability distribution
            activations_normalized = torch.softmax(all_activations, dim=0)
            entropy = -torch.sum(activations_normalized * torch.log(activations_normalized + 1e-8))
            return entropy.item()
        except Exception:
            return 1.0
    
    def _get_default_activation_metrics(self) -> Dict[str, float]:
        """Get default activation metrics."""
        return {
            'variance': 1.0,
            'mean': 0.0,
            'sparsity': 0.0,
            'entropy': 1.0
        }
    
    def clear_cache(self):
        """Clear activation analysis cache."""
        self._cache.clear()
    
    def cleanup(self):
        """Cleanup resources and remove hooks."""
        # Remove all hooks
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        
        # Clear cache
        self.clear_cache()
    
    def _get_default_logger(self):
        """Get default logger if none provided."""
        class DefaultLogger:
            def log_warning(self, msg): print(f"WARNING: {msg}")
            def log_error(self, msg): print(f"ERROR: {msg}")
            def log_info(self, msg): print(f"INFO: {msg}")
        return DefaultLogger()
