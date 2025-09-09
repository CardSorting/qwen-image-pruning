"""
Attention Analyzer

Specialized module for analyzing attention patterns, computing attention head importance,
and providing attention-based insights for pruning decisions.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from ...core.interfaces import ILogger


class AttentionAnalyzer:
    """Analyzes attention patterns and computes attention head importance."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._get_default_logger()
        self._cache = {}
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def analyze_attention_patterns(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, List[float]]:
        """Analyze attention patterns across the model with advanced metrics."""
        patterns = {
            'text_encoder_attention': [],
            'transformer_attention': [],
            'cross_attention': [],
            'attention_diversity': [],
            'attention_concentration': [],
            'attention_entropy': []
        }
        
        # Analyze text encoder attention patterns
        if hasattr(model, 'text_encoder') and hasattr(model.text_encoder, 'model'):
            if hasattr(model.text_encoder.model, 'layers'):
                for layer in model.text_encoder.model.layers:
                    if hasattr(layer, 'self_attn'):
                        attention_analysis = self.analyze_layer_attention(layer.self_attn, sample_data)
                        patterns['text_encoder_attention'].append(attention_analysis['entropy'])
                        patterns['attention_diversity'].append(attention_analysis['diversity'])
                        patterns['attention_concentration'].append(attention_analysis['concentration'])
                        patterns['attention_entropy'].append(attention_analysis['entropy'])
        
        # Analyze transformer attention patterns
        if hasattr(model, 'transformer') and hasattr(model.transformer, 'transformer_blocks'):
            for block in model.transformer.transformer_blocks:
                if hasattr(block, 'attn1'):
                    attention_analysis = self.analyze_layer_attention(block.attn1, sample_data)
                    patterns['transformer_attention'].append(attention_analysis['entropy'])
                    patterns['attention_diversity'].append(attention_analysis['diversity'])
                    patterns['attention_concentration'].append(attention_analysis['concentration'])
                    patterns['attention_entropy'].append(attention_analysis['entropy'])
        
        return patterns
    
    def analyze_layer_attention(self, layer, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
        """Analyze attention patterns for a single layer."""
        try:
            # Get attention module
            attention_module = self._get_attention_module(layer)
            if attention_module is None:
                return self._get_default_attention_metrics()
            
            # Compute various attention metrics
            entropy = self._compute_attention_entropy(attention_module, sample_data)
            diversity = self._compute_attention_diversity(attention_module, sample_data)
            concentration = self._compute_attention_concentration(attention_module, sample_data)
            
            return {
                'entropy': entropy,
                'diversity': diversity,
                'concentration': concentration
            }
        except Exception as e:
            self.logger.log_warning(f"Error analyzing layer attention: {e}")
            return self._get_default_attention_metrics()
    
    def compute_head_importance(self, layer, num_heads: int, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> List[float]:
        """Compute attention head importance using multiple metrics."""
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
            
            # Attention pattern importance
            attention_importance = self._compute_head_attention_importance(
                attention_module, head_idx, num_heads, sample_data
            )
            
            # Combine metrics
            weight_importance = (q_mag + k_mag + v_mag) / 3.0
            gradient_importance = (q_grad_mag + k_grad_mag + v_grad_mag) / 3.0
            
            # Weighted combination
            total_importance = (
                weight_importance * 0.5 + 
                gradient_importance * 0.3 + 
                attention_importance * 0.2
            )
            head_importance.append(total_importance)
        
        return head_importance
    
    def _compute_attention_entropy(self, attention_module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute attention entropy for pattern analysis."""
        try:
            # Get attention weights if available
            if hasattr(attention_module, 'attention_weights'):
                weights = attention_module.attention_weights
            else:
                # Estimate from projection weights
                if hasattr(attention_module, 'q_proj'):
                    weights = attention_module.q_proj.weight
                elif hasattr(attention_module, 'to_q'):
                    weights = attention_module.to_q.weight
                else:
                    return 1.0  # Default entropy
            
            # Compute entropy of weight distribution
            weights_flat = weights.flatten()
            weights_normalized = torch.softmax(weights_flat, dim=0)
            entropy = -torch.sum(weights_normalized * torch.log(weights_normalized + 1e-8))
            return entropy.item()
        except Exception:
            return 1.0  # Default entropy
    
    def _compute_attention_diversity(self, attention_module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute attention diversity metric."""
        try:
            # Get attention weights
            if hasattr(attention_module, 'q_proj'):
                weights = attention_module.q_proj.weight
            elif hasattr(attention_module, 'to_q'):
                weights = attention_module.to_q.weight
            else:
                return 1.0
            
            # Compute diversity as the standard deviation of attention weights
            weights_flat = weights.flatten()
            diversity = torch.std(weights_flat).item()
            return diversity
        except Exception:
            return 1.0
    
    def _compute_attention_concentration(self, attention_module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute attention concentration metric."""
        try:
            # Get attention weights
            if hasattr(attention_module, 'q_proj'):
                weights = attention_module.q_proj.weight
            elif hasattr(attention_module, 'to_q'):
                weights = attention_module.to_q.weight
            else:
                return 1.0
            
            # Compute concentration as the max value divided by mean
            weights_flat = weights.flatten()
            concentration = torch.max(weights_flat).item() / (torch.mean(torch.abs(weights_flat)).item() + 1e-8)
            return concentration
        except Exception:
            return 1.0
    
    def _compute_head_attention_importance(self, attention_module, head_idx: int, num_heads: int, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> float:
        """Compute attention pattern importance for a specific head using actual attention computation."""
        try:
            if sample_data is None:
                return 1.0
            
            # Get Q, K, V projections
            q_proj, k_proj, v_proj = self._get_attention_projections(attention_module)
            if q_proj is None or k_proj is None or v_proj is None:
                return 1.0
            
            # Prepare input data
            if 'input_ids' in sample_data:
                input_ids = sample_data['input_ids'].to(self._device)
                seq_len = input_ids.shape[1]
            elif 'hidden_states' in sample_data:
                hidden_states = sample_data['hidden_states'].to(self._device)
                seq_len = hidden_states.shape[1]
            else:
                # Fallback to dummy input
                seq_len = 512
                dummy_input = torch.randn(1, seq_len, q_proj.in_features, device=self._device)
            
            # Compute Q, K, V for the specific head
            head_dim = q_proj.out_features // num_heads
            start_idx = head_idx * head_dim
            end_idx = (head_idx + 1) * head_dim
            
            # Extract head-specific weights
            q_head_weight = q_proj.weight[start_idx:end_idx]
            k_head_weight = k_proj.weight[start_idx:end_idx]
            v_head_weight = v_proj.weight[start_idx:end_idx]
            
            # Compute attention patterns
            if 'input_ids' in sample_data:
                # For text encoder, we need embeddings
                if hasattr(attention_module, 'embed_tokens'):
                    embeddings = attention_module.embed_tokens(input_ids)
                else:
                    # Fallback: use random embeddings
                    embeddings = torch.randn(1, seq_len, q_proj.in_features, device=self._device)
            elif 'hidden_states' in sample_data:
                embeddings = hidden_states
            else:
                embeddings = dummy_input
            
            # Compute Q, K, V for this head
            q_head = torch.matmul(embeddings, q_head_weight.T)
            k_head = torch.matmul(embeddings, k_head_weight.T)
            v_head = torch.matmul(embeddings, v_head_weight.T)
            
            # Compute attention scores
            attention_scores = torch.matmul(q_head, k_head.transpose(-2, -1)) / (head_dim ** 0.5)
            attention_weights = torch.softmax(attention_scores, dim=-1)
            
            # Compute attention importance metrics
            # 1. Attention entropy (higher entropy = more diverse attention = more important)
            attention_entropy = -torch.sum(attention_weights * torch.log(attention_weights + 1e-8), dim=-1)
            avg_entropy = torch.mean(attention_entropy).item()
            
            # 2. Attention concentration (how focused the attention is)
            max_attention = torch.max(attention_weights, dim=-1)[0]
            avg_concentration = torch.mean(max_attention).item()
            
            # 3. Attention variance (how much attention varies across positions)
            attention_variance = torch.var(attention_weights, dim=-1)
            avg_variance = torch.mean(attention_variance).item()
            
            # 4. Weight magnitude importance
            q_mag = torch.norm(q_head_weight).item()
            k_mag = torch.norm(k_head_weight).item()
            v_mag = torch.norm(v_head_weight).item()
            weight_magnitude = (q_mag + k_mag + v_mag) / 3.0
            
            # Combine metrics with weights
            total_importance = (
                avg_entropy * 0.3 +           # Higher entropy = more important
                (1.0 - avg_concentration) * 0.2 +  # Lower concentration = more important
                avg_variance * 0.2 +          # Higher variance = more important
                weight_magnitude * 0.3        # Higher weight magnitude = more important
            )
            
            return min(10.0, max(0.1, total_importance))  # Clamp to reasonable range
            
        except Exception as e:
            self.logger.log_warning(f"Error computing head attention importance: {e}")
            return 1.0
    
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
    
    def _get_default_attention_metrics(self) -> Dict[str, float]:
        """Get default attention metrics."""
        return {
            'entropy': 1.0,
            'diversity': 1.0,
            'concentration': 1.0
        }
    
    def clear_cache(self):
        """Clear attention analysis cache."""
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
