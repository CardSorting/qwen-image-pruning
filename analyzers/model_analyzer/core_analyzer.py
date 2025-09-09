"""
Core Model Analyzer

Main orchestrator for comprehensive model analysis with separation of concerns.
Coordinates different analysis modules to provide complete model insights.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import time
import gc
from ...core.base import BaseAnalyzer
from ...core.types import ModelAnalysis, LayerInfo, AttentionHeadInfo
from ...core.interfaces import ILogger

from .importance_computer import ImportanceComputer
from .attention_analyzer import AttentionAnalyzer
from .gradient_analyzer import GradientAnalyzer
from .activation_analyzer import ActivationAnalyzer
from .recommendation_engine import RecommendationEngine
from .memory_analyzer import MemoryAnalyzer


class ModelAnalyzer(BaseAnalyzer):
    """Production-level model analyzer with modular architecture.
    
    Provides comprehensive analysis using specialized modules:
    - ImportanceComputer: Layer and head importance computation
    - AttentionAnalyzer: Attention pattern analysis
    - GradientAnalyzer: Gradient-based analysis
    - ActivationAnalyzer: Activation pattern analysis
    - RecommendationEngine: Pruning recommendations
    - MemoryAnalyzer: Memory usage analysis
    """
    
    def __init__(self, logger: Optional[ILogger] = None):
        super().__init__(logger)
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize specialized analyzers
        self.importance_computer = ImportanceComputer(logger)
        self.attention_analyzer = AttentionAnalyzer(logger)
        self.gradient_analyzer = GradientAnalyzer(logger)
        self.activation_analyzer = ActivationAnalyzer(logger)
        self.recommendation_engine = RecommendationEngine(logger)
        self.memory_analyzer = MemoryAnalyzer(logger)
        
        # Analysis cache
        self._analysis_cache = {}
    
    def analyze(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> ModelAnalysis:
        """Analyze the complete model structure with advanced importance computation.
        
        Args:
            model: The Qwen-Image model to analyze
            sample_data: Optional sample data for gradient and activation analysis
            
        Returns:
            ModelAnalysis: Comprehensive analysis results
        """
        self.logger.log_info("Starting production-level model analysis...")
        start_time = time.time()
        
        try:
            # Move model to device for analysis
            original_device = next(model.parameters()).device
            model = model.to(self._device)
            
            # Clear previous analysis cache
            self._clear_analysis_cache()
            
            # Analyze each component with specialized modules
            self.logger.log_info("Analyzing text encoder...")
            text_encoder_analysis = self._analyze_text_encoder_advanced(model, sample_data)
            
            self.logger.log_info("Analyzing transformer...")
            transformer_analysis = self._analyze_transformer_advanced(model, sample_data)
            
            self.logger.log_info("Analyzing VAE...")
            vae_analysis = self._analyze_vae_advanced(model, sample_data)
            
            # Compute overall metrics
            self.logger.log_info("Computing overall metrics...")
            total_parameters = self._count_total_parameters(model)
            memory_analysis = self.memory_analyzer.estimate_memory_usage(model)
            
            # Convert complex memory analysis to simple format for ModelAnalysis
            memory_usage = {}
            if 'memory_usage' in memory_analysis and 'total' in memory_analysis['memory_usage']:
                total_memory = memory_analysis['memory_usage']['total']
                memory_usage = {
                    'total_float32': total_memory.get('float32', 0.0),
                    'total_float16': total_memory.get('float16', 0.0),
                    'total_int8': total_memory.get('int8', 0.0),
                    'total_int4': total_memory.get('int4', 0.0)
                }
            else:
                # Fallback: estimate from parameters
                memory_usage = {
                    'total_float32': total_parameters * 4 / (1024**3),
                    'total_float16': total_parameters * 2 / (1024**3),
                    'total_int8': total_parameters * 1 / (1024**3),
                    'total_int4': total_parameters * 0.5 / (1024**3)
                }
            
            # Analyze attention patterns with specialized analyzer
            self.logger.log_info("Analyzing attention patterns...")
            attention_patterns = self.attention_analyzer.analyze_attention_patterns(model, sample_data)
            
            # Compute layer importance using specialized computer
            self.logger.log_info("Computing layer importance...")
            layer_importance = self.importance_computer.compute_layer_importance(model, sample_data)
            
            # Generate advanced pruning recommendations
            self.logger.log_info("Generating pruning recommendations...")
            recommendations = self.recommendation_engine.generate_recommendations(
                text_encoder_analysis, transformer_analysis, vae_analysis, layer_importance
            )
            
            # Create comprehensive analysis
            analysis = ModelAnalysis(
                text_encoder=text_encoder_analysis,
                transformer=transformer_analysis,
                vae=vae_analysis,
                total_parameters=total_parameters,
                memory_usage=memory_usage,
                attention_patterns=attention_patterns,
                layer_importance=layer_importance,
                recommended_layers_to_remove=recommendations['layers_to_remove'],
                recommended_heads_to_remove=recommendations['heads_to_remove'],
                recommended_sparsity=recommendations['sparsity']
            )
            
            # Move model back to original device
            model = model.to(original_device)
            
            # Cleanup resources
            self._cleanup_analysis_resources()
            
            analysis_time = time.time() - start_time
            self.logger.log_info(f"Model analysis completed successfully in {analysis_time:.2f}s")
            return analysis
            
        except Exception as e:
            self.logger.log_error(f"Error during model analysis: {e}")
            self._cleanup_analysis_resources()
            raise
    
    def compute_layer_importance(self, model: torch.nn.Module) -> Dict[str, float]:
        """Compute importance scores for each layer."""
        return self.importance_computer.compute_layer_importance(model)
    
    def compute_head_importance(self, model: torch.nn.Module) -> Dict[str, List[float]]:
        """Compute importance scores for attention heads."""
        head_importance = {}
        
        # Text encoder heads
        if hasattr(model, 'text_encoder') and hasattr(model.text_encoder, 'model'):
            if hasattr(model.text_encoder.model, 'layers'):
                for i, layer in enumerate(model.text_encoder.model.layers):
                    num_heads = getattr(layer.self_attn, 'num_heads', 8)
                    head_importance[f'text_encoder_layer_{i}'] = self.importance_computer.compute_head_importance(layer, num_heads)
        
        # Transformer heads
        if hasattr(model, 'transformer') and hasattr(model.transformer, 'transformer_blocks'):
            for i, block in enumerate(model.transformer.transformer_blocks):
                num_heads = getattr(block.attn1, 'heads', 8)
                head_importance[f'transformer_layer_{i}'] = self.importance_computer.compute_head_importance(block, num_heads)
        
        return head_importance
    
    def _analyze_text_encoder_advanced(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Analyze text encoder using specialized analyzers."""
        analysis = {
            'num_layers': 0,
            'hidden_size': 0,
            'num_attention_heads': 0,
            'intermediate_size': 0,
            'parameters_per_layer': [],
            'layer_info': []
        }
        
        if not hasattr(model, 'text_encoder'):
            return analysis
        
        text_encoder = model.text_encoder
        
        # Get basic configuration
        if hasattr(text_encoder, 'config'):
            config = text_encoder.config
            analysis['hidden_size'] = getattr(config, 'hidden_size', 0)
            analysis['num_attention_heads'] = getattr(config, 'num_attention_heads', 0)
            analysis['intermediate_size'] = getattr(config, 'intermediate_size', 0)
        
        # Analyze layers with specialized analyzers
        if hasattr(text_encoder, 'model') and hasattr(text_encoder.model, 'layers'):
            layers = text_encoder.model.layers
            analysis['num_layers'] = len(layers)
            
            for i, layer in enumerate(layers):
                layer_params = sum(p.numel() for p in layer.parameters())
                analysis['parameters_per_layer'].append(layer_params)
                
                # Use specialized analyzers
                layer_importance = self.importance_computer.compute_single_layer_importance(layer, sample_data)
                attention_analysis = self.attention_analyzer.analyze_layer_attention(layer, sample_data)
                activation_analysis = self.activation_analyzer.analyze_layer_activations(layer, sample_data)
                
                # Store layer info
                layer_info = LayerInfo(
                    name=f"text_encoder_layer_{i}",
                    layer_type=type(layer).__name__,
                    parameters=layer_params,
                    importance_score=layer_importance,
                    can_prune=True
                )
                analysis['layer_info'].append(layer_info)
                
                # Add specialized analysis results
                analysis[f'layer_{i}_importance'] = layer_importance
                analysis[f'layer_{i}_attention'] = attention_analysis
                analysis[f'layer_{i}_activation'] = activation_analysis
        
        return analysis
    
    def _analyze_transformer_advanced(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Analyze transformer using specialized analyzers."""
        analysis = {
            'num_layers': 0,
            'num_attention_heads': 0,
            'attention_head_dim': 0,
            'parameters_per_layer': [],
            'layer_info': []
        }
        
        if not hasattr(model, 'transformer'):
            return analysis
        
        transformer = model.transformer
        
        # Get basic configuration
        if hasattr(transformer, 'config'):
            config = transformer.config
            analysis['num_layers'] = getattr(config, 'num_layers', 0)
            analysis['num_attention_heads'] = getattr(config, 'num_attention_heads', 0)
            analysis['attention_head_dim'] = getattr(config, 'attention_head_dim', 0)
        
        # Analyze transformer blocks with specialized analyzers
        if hasattr(transformer, 'transformer_blocks'):
            blocks = transformer.transformer_blocks
            analysis['num_layers'] = len(blocks)
            
            for i, block in enumerate(blocks):
                block_params = sum(p.numel() for p in block.parameters())
                analysis['parameters_per_layer'].append(block_params)
                
                # Use specialized analyzers
                block_importance = self.importance_computer.compute_single_layer_importance(block, sample_data)
                attention_analysis = self.attention_analyzer.analyze_layer_attention(block, sample_data)
                activation_analysis = self.activation_analyzer.analyze_layer_activations(block, sample_data)
                
                # Store layer info
                layer_info = LayerInfo(
                    name=f"transformer_block_{i}",
                    layer_type=type(block).__name__,
                    parameters=block_params,
                    importance_score=block_importance,
                    can_prune=True
                )
                analysis['layer_info'].append(layer_info)
                
                # Add specialized analysis results
                analysis[f'block_{i}_importance'] = block_importance
                analysis[f'block_{i}_attention'] = attention_analysis
                analysis[f'block_{i}_activation'] = activation_analysis
        
        return analysis
    
    def _analyze_vae_advanced(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Analyze VAE using specialized analyzers."""
        analysis = {
            'num_parameters': 0,
            'encoder_parameters': 0,
            'decoder_parameters': 0,
            'latent_dim': 0,
            'encoder_layers': [],
            'decoder_layers': []
        }
        
        if not hasattr(model, 'vae'):
            return analysis
        
        vae = model.vae
        analysis['num_parameters'] = sum(p.numel() for p in vae.parameters())
        
        # Get latent dimension
        if hasattr(vae, 'config'):
            analysis['latent_dim'] = getattr(vae.config, 'z_dim', 0)
        
        # Analyze encoder with specialized analyzers
        if hasattr(vae, 'encoder'):
            encoder_params = sum(p.numel() for p in vae.encoder.parameters())
            analysis['encoder_parameters'] = encoder_params
            
            # Analyze encoder layers
            for i, layer in enumerate(vae.encoder.children()):
                layer_params = sum(p.numel() for p in layer.parameters())
                layer_importance = self.importance_computer.compute_single_layer_importance(layer, sample_data)
                activation_analysis = self.activation_analyzer.analyze_layer_activations(layer, sample_data)
                
                layer_info = LayerInfo(
                    name=f"vae_encoder_layer_{i}",
                    layer_type=type(layer).__name__,
                    parameters=layer_params,
                    importance_score=layer_importance,
                    can_prune=True
                )
                analysis['encoder_layers'].append(layer_info)
                
                # Add specialized analysis results
                analysis[f'encoder_layer_{i}_importance'] = layer_importance
                analysis[f'encoder_layer_{i}_activation'] = activation_analysis
        
        # Analyze decoder with specialized analyzers
        if hasattr(vae, 'decoder'):
            decoder_params = sum(p.numel() for p in vae.decoder.parameters())
            analysis['decoder_parameters'] = decoder_params
            
            # Analyze decoder layers
            for i, layer in enumerate(vae.decoder.children()):
                layer_params = sum(p.numel() for p in layer.parameters())
                layer_importance = self.importance_computer.compute_single_layer_importance(layer, sample_data)
                activation_analysis = self.activation_analyzer.analyze_layer_activations(layer, sample_data)
                
                layer_info = LayerInfo(
                    name=f"vae_decoder_layer_{i}",
                    layer_type=type(layer).__name__,
                    parameters=layer_params,
                    importance_score=layer_importance,
                    can_prune=True
                )
                analysis['decoder_layers'].append(layer_info)
                
                # Add specialized analysis results
                analysis[f'decoder_layer_{i}_importance'] = layer_importance
                analysis[f'decoder_layer_{i}_activation'] = activation_analysis
        
        return analysis
    
    def _count_total_parameters(self, model: torch.nn.Module) -> int:
        """Count total parameters in the model."""
        return sum(p.numel() for p in model.parameters())
    
    def _clear_analysis_cache(self):
        """Clear all analysis caches."""
        self._analysis_cache.clear()
        # Clear caches in specialized analyzers
        self.importance_computer.clear_cache()
        self.attention_analyzer.clear_cache()
        self.gradient_analyzer.clear_cache()
        self.activation_analyzer.clear_cache()
        self.memory_analyzer.clear_cache()
        
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def _cleanup_analysis_resources(self):
        """Cleanup analysis resources."""
        # Cleanup resources in specialized analyzers
        self.importance_computer.cleanup()
        self.attention_analyzer.cleanup()
        self.gradient_analyzer.cleanup()
        self.activation_analyzer.cleanup()
        self.memory_analyzer.cleanup()
        
        # Clear main cache
        self._clear_analysis_cache()
