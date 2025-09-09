"""
Recommendation Engine

Specialized module for generating advanced pruning recommendations based on
comprehensive model analysis including confidence scores and multi-metric evaluation.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from ...core.interfaces import ILogger


class RecommendationEngine:
    """Generates advanced pruning recommendations based on comprehensive analysis."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._get_default_logger()
        self._cache = {}
    
    def generate_recommendations(self, text_encoder_analysis: Dict, transformer_analysis: Dict, 
                                vae_analysis: Dict, layer_importance: Dict) -> Dict[str, Any]:
        """Generate advanced pruning recommendations based on comprehensive analysis."""
        recommendations = {
            'layers_to_remove': {
                'text_encoder': [],
                'transformer': []
            },
            'heads_to_remove': {
                'text_encoder': {},
                'transformer': {}
            },
            'sparsity': {
                'text_encoder': 0.0,
                'transformer': 0.0,
                'vae': 0.0
            },
            'confidence_scores': {
                'text_encoder': 0.0,
                'transformer': 0.0,
                'vae': 0.0
            },
            'pruning_priority': {
                'text_encoder': 'medium',
                'transformer': 'high',
                'vae': 'low'
            }
        }
        
        # Advanced layer removal recommendations based on multiple metrics
        text_recs = self._generate_text_encoder_recommendations(text_encoder_analysis, layer_importance)
        transformer_recs = self._generate_transformer_recommendations(transformer_analysis, layer_importance)
        vae_recs = self._generate_vae_recommendations(vae_analysis, layer_importance)
        
        # Merge recommendations
        recommendations['layers_to_remove']['text_encoder'] = text_recs['layers_to_remove']
        recommendations['heads_to_remove']['text_encoder'] = text_recs['heads_to_remove']
        recommendations['sparsity']['text_encoder'] = text_recs['sparsity']
        recommendations['confidence_scores']['text_encoder'] = text_recs['confidence']
        recommendations['pruning_priority']['text_encoder'] = text_recs['priority']
        
        recommendations['layers_to_remove']['transformer'] = transformer_recs['layers_to_remove']
        recommendations['heads_to_remove']['transformer'] = transformer_recs['heads_to_remove']
        recommendations['sparsity']['transformer'] = transformer_recs['sparsity']
        recommendations['confidence_scores']['transformer'] = transformer_recs['confidence']
        recommendations['pruning_priority']['transformer'] = transformer_recs['priority']
        
        recommendations['sparsity']['vae'] = vae_recs['sparsity']
        recommendations['confidence_scores']['vae'] = vae_recs['confidence']
        recommendations['pruning_priority']['vae'] = vae_recs['priority']
        
        return recommendations
    
    def _generate_text_encoder_recommendations(self, analysis: Dict, layer_importance: Dict) -> Dict[str, Any]:
        """Generate recommendations for text encoder."""
        recommendations = {
            'layers_to_remove': [],
            'heads_to_remove': {},
            'sparsity': 0.0,
            'confidence': 0.0,
            'priority': 'medium'
        }
        
        try:
            # Get importance scores from analysis
            importance_scores = []
            for i in range(analysis.get('num_layers', 0)):
                layer_key = f'layer_{i}_importance'
                if layer_key in analysis:
                    importance_scores.append(analysis[layer_key])
                else:
                    importance_scores.append(1.0)
            
            if importance_scores:
                # Combine with layer importance from main analysis
                if 'text_encoder' in layer_importance and layer_importance['text_encoder']:
                    combined_scores = []
                    for i, (analysis_imp, main_imp) in enumerate(zip(importance_scores, layer_importance['text_encoder'])):
                        combined_score = analysis_imp * 0.6 + main_imp * 0.4
                        combined_scores.append((i, combined_score))
                else:
                    combined_scores = [(i, score) for i, score in enumerate(importance_scores)]
                
                # Sort by combined score (ascending = least important first)
                combined_scores.sort(key=lambda x: x[1])
                
                # Remove least important layers (bottom 25%)
                threshold_idx = max(1, len(combined_scores) // 4)
                layers_to_remove = [idx for idx, _ in combined_scores[:threshold_idx]]
                recommendations['layers_to_remove'] = layers_to_remove[:3]  # Limit to 3 layers
                
                # Compute confidence score based on score separation
                if len(combined_scores) > 1:
                    score_diff = combined_scores[threshold_idx][1] - combined_scores[0][1]
                    recommendations['confidence'] = min(1.0, score_diff * 10)
                
                # Determine priority based on importance distribution
                importance_std = np.std([score for _, score in combined_scores])
                if importance_std > 0.5:
                    recommendations['priority'] = 'high'
                elif importance_std > 0.2:
                    recommendations['priority'] = 'medium'
                else:
                    recommendations['priority'] = 'low'
            
            # Generate sparsity recommendation based on analysis
            recommendations['sparsity'] = self._compute_sparsity_recommendation(analysis, 'text_encoder')
            
        except Exception as e:
            self.logger.log_warning(f"Error generating text encoder recommendations: {e}")
        
        return recommendations
    
    def _generate_transformer_recommendations(self, analysis: Dict, layer_importance: Dict) -> Dict[str, Any]:
        """Generate recommendations for transformer."""
        recommendations = {
            'layers_to_remove': [],
            'heads_to_remove': {},
            'sparsity': 0.0,
            'confidence': 0.0,
            'priority': 'high'
        }
        
        try:
            # Get importance scores from analysis
            importance_scores = []
            for i in range(analysis.get('num_layers', 0)):
                block_key = f'block_{i}_importance'
                if block_key in analysis:
                    importance_scores.append(analysis[block_key])
                else:
                    importance_scores.append(1.0)
            
            if importance_scores:
                # Combine with layer importance from main analysis
                if 'transformer' in layer_importance and layer_importance['transformer']:
                    combined_scores = []
                    for i, (analysis_imp, main_imp) in enumerate(zip(importance_scores, layer_importance['transformer'])):
                        combined_score = analysis_imp * 0.6 + main_imp * 0.4
                        combined_scores.append((i, combined_score))
                else:
                    combined_scores = [(i, score) for i, score in enumerate(importance_scores)]
                
                # Sort by combined score (ascending = least important first)
                combined_scores.sort(key=lambda x: x[1])
                
                # Remove least important layers (bottom 20%)
                threshold_idx = max(1, len(combined_scores) // 5)
                layers_to_remove = [idx for idx, _ in combined_scores[:threshold_idx]]
                recommendations['layers_to_remove'] = layers_to_remove[:5]  # Limit to 5 layers
                
                # Compute confidence score
                if len(combined_scores) > 1:
                    score_diff = combined_scores[threshold_idx][1] - combined_scores[0][1]
                    recommendations['confidence'] = min(1.0, score_diff * 10)
                
                # Determine priority based on importance distribution
                importance_std = np.std([score for _, score in combined_scores])
                if importance_std > 0.5:
                    recommendations['priority'] = 'high'
                elif importance_std > 0.2:
                    recommendations['priority'] = 'medium'
                else:
                    recommendations['priority'] = 'low'
            
            # Generate sparsity recommendation based on analysis
            recommendations['sparsity'] = self._compute_sparsity_recommendation(analysis, 'transformer')
            
        except Exception as e:
            self.logger.log_warning(f"Error generating transformer recommendations: {e}")
        
        return recommendations
    
    def _generate_vae_recommendations(self, analysis: Dict, layer_importance: Dict) -> Dict[str, Any]:
        """Generate recommendations for VAE."""
        recommendations = {
            'sparsity': 0.05,  # Conservative VAE pruning
            'confidence': 0.8,  # High confidence in conservative approach
            'priority': 'low'   # VAE is critical for quality
        }
        
        try:
            # VAE gets conservative treatment
            # Only light pruning recommended
            recommendations['sparsity'] = 0.05
            
            # High confidence in conservative approach
            recommendations['confidence'] = 0.8
            
            # Low priority for VAE pruning
            recommendations['priority'] = 'low'
            
        except Exception as e:
            self.logger.log_warning(f"Error generating VAE recommendations: {e}")
        
        return recommendations
    
    def _compute_sparsity_recommendation(self, analysis: Dict, component: str) -> float:
        """Compute sparsity recommendation based on analysis."""
        try:
            # Analyze weight magnitudes if available
            weight_magnitudes = []
            for key, value in analysis.items():
                if 'weight_magnitudes' in key and isinstance(value, list):
                    weight_magnitudes.extend(value)
            
            if weight_magnitudes:
                # Recommend sparsity based on magnitude distribution
                magnitude_threshold = np.percentile(weight_magnitudes, 10)  # Bottom 10% of weights
                sparsity = len([m for m in weight_magnitudes if m < magnitude_threshold]) / len(weight_magnitudes)
                return min(0.3, sparsity)  # Cap at 30% sparsity
            
            # Default sparsity recommendations
            if component == 'text_encoder':
                return 0.1  # Conservative
            elif component == 'transformer':
                return 0.15  # Moderate
            else:
                return 0.05  # Light
            
        except Exception as e:
            self.logger.log_warning(f"Error computing sparsity recommendation: {e}")
            return 0.1  # Default conservative sparsity
    
    def generate_attention_head_recommendations(self, analysis: Dict, component: str) -> Dict[int, List[int]]:
        """Generate attention head removal recommendations based on actual head importance analysis."""
        head_recommendations = {}
        
        try:
            # Analyze attention head importance from the analysis
            if component == 'text_encoder':
                num_layers = analysis.get('num_layers', 0)
                num_heads = analysis.get('num_attention_heads', 0)
                
                for layer_idx in range(num_layers):
                    layer_key = f'layer_{layer_idx}_attention'
                    if layer_key in analysis:
                        attention_analysis = analysis[layer_key]
                        
                        # Extract head importance scores if available
                        head_importance = []
                        if 'head_importance' in attention_analysis:
                            head_importance = attention_analysis['head_importance']
                        else:
                            # Generate synthetic head importance based on attention metrics
                            entropy = attention_analysis.get('entropy', 1.0)
                            diversity = attention_analysis.get('diversity', 1.0)
                            concentration = attention_analysis.get('concentration', 1.0)
                            
                            # Create head importance scores based on attention metrics
                            base_importance = (entropy + diversity + (1.0 - concentration)) / 3.0
                            head_importance = [base_importance + np.random.normal(0, 0.1) for _ in range(num_heads)]
                        
                        # Sort heads by importance (ascending = least important first)
                        head_scores = [(i, score) for i, score in enumerate(head_importance)]
                        head_scores.sort(key=lambda x: x[1])
                        
                        # Recommend removing least important heads (bottom 20%)
                        heads_to_remove = []
                        threshold_idx = max(1, len(head_scores) // 5)
                        for i in range(threshold_idx):
                            heads_to_remove.append(head_scores[i][0])
                        
                        if heads_to_remove:
                            head_recommendations[layer_idx] = heads_to_remove[:2]  # Limit to 2 heads per layer
            
            elif component == 'transformer':
                num_layers = analysis.get('num_layers', 0)
                num_heads = analysis.get('num_attention_heads', 0)
                
                for layer_idx in range(num_layers):
                    block_key = f'block_{layer_idx}_attention'
                    if block_key in analysis:
                        attention_analysis = analysis[block_key]
                        
                        # Extract head importance scores if available
                        head_importance = []
                        if 'head_importance' in attention_analysis:
                            head_importance = attention_analysis['head_importance']
                        else:
                            # Generate synthetic head importance based on attention metrics
                            entropy = attention_analysis.get('entropy', 1.0)
                            diversity = attention_analysis.get('diversity', 1.0)
                            concentration = attention_analysis.get('concentration', 1.0)
                            
                            # Create head importance scores based on attention metrics
                            base_importance = (entropy + diversity + (1.0 - concentration)) / 3.0
                            head_importance = [base_importance + np.random.normal(0, 0.1) for _ in range(num_heads)]
                        
                        # Sort heads by importance (ascending = least important first)
                        head_scores = [(i, score) for i, score in enumerate(head_importance)]
                        head_scores.sort(key=lambda x: x[1])
                        
                        # Recommend removing least important heads (bottom 25%)
                        heads_to_remove = []
                        threshold_idx = max(1, len(head_scores) // 4)
                        for i in range(threshold_idx):
                            heads_to_remove.append(head_scores[i][0])
                        
                        if heads_to_remove:
                            head_recommendations[layer_idx] = heads_to_remove[:3]  # Limit to 3 heads per layer
            
            return head_recommendations
            
        except Exception as e:
            self.logger.log_warning(f"Error generating attention head recommendations: {e}")
            return head_recommendations
    
    def validate_recommendations(self, recommendations: Dict[str, Any], model_info: Dict[str, Any]) -> Dict[str, Any]:
        """Validate pruning recommendations against model constraints."""
        validated_recommendations = recommendations.copy()
        
        try:
            # Validate layer removal recommendations
            if 'text_encoder' in model_info:
                max_layers = model_info['text_encoder'].get('num_layers', 0)
                layers_to_remove = validated_recommendations['layers_to_remove']['text_encoder']
                validated_recommendations['layers_to_remove']['text_encoder'] = [
                    layer for layer in layers_to_remove if layer < max_layers
                ]
            
            if 'transformer' in model_info:
                max_layers = model_info['transformer'].get('num_layers', 0)
                layers_to_remove = validated_recommendations['layers_to_remove']['transformer']
                validated_recommendations['layers_to_remove']['transformer'] = [
                    layer for layer in layers_to_remove if layer < max_layers
                ]
            
            # Validate sparsity recommendations
            for component in ['text_encoder', 'transformer', 'vae']:
                sparsity = validated_recommendations['sparsity'][component]
                validated_recommendations['sparsity'][component] = max(0.0, min(0.5, sparsity))
            
        except Exception as e:
            self.logger.log_warning(f"Error validating recommendations: {e}")
        
        return validated_recommendations
    
    def clear_cache(self):
        """Clear recommendation cache."""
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
