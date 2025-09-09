"""
Production-level structured pruner for Qwen-Image models.
Handles removal of entire components like layers and attention heads with
comprehensive error handling, real architecture manipulation, and advanced
pruning strategies.
"""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import copy
import gc
from typing import Dict, List, Optional, Any, Tuple, Union
from ..core.base import BasePruner
from ..core.types import PruningConfig, PruningResult, PruningMetrics, LayerInfo, AttentionHeadInfo
from ..core.interfaces import ILogger
import warnings


class StructuredPruner(BasePruner):
    """Production-level structured pruner for removing entire model components."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        super().__init__(logger)
        self.pruning_history = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model_architecture_cache = {}
        self._importance_scores_cache = {}
    
    def prune(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Prune a model using production-level structured pruning techniques."""
        self.logger.log_info("Starting production-level structured pruning...")
        
        try:
            # Validate configuration and model
            validation_warnings = self._validate_pruning_config(model, config)
            if validation_warnings:
                for warning in validation_warnings:
                    self.logger.log_warning(warning)
            
            # Analyze model architecture
            architecture_info = self._analyze_model_architecture(model)
            
            # Create a deep copy of the model for pruning
            pruned_model = self._create_pruning_copy(model)
            
            # Apply structured pruning with proper error handling
            pruning_operations = []
            
            # 1. Prune text encoder layers
            if config.text_encoder_layers_to_remove:
                result = self._prune_text_encoder_layers_advanced(
                    pruned_model, config.text_encoder_layers_to_remove, architecture_info
                )
                if result['success']:
                    pruning_operations.append(('text_encoder_layers', result))
                else:
                    self.logger.log_error(f"Text encoder layer pruning failed: {result['error']}")
            
            # 2. Prune transformer layers
            if config.transformer_layers_to_remove:
                result = self._prune_transformer_layers_advanced(
                    pruned_model, config.transformer_layers_to_remove, architecture_info
                )
                if result['success']:
                    pruning_operations.append(('transformer_layers', result))
                else:
                    self.logger.log_error(f"Transformer layer pruning failed: {result['error']}")
            
            # 3. Prune attention heads
            if config.attention_heads_to_remove:
                result = self._prune_attention_heads_advanced(
                    pruned_model, config.attention_heads_to_remove, architecture_info
                )
                if result['success']:
                    pruning_operations.append(('attention_heads', result))
                else:
                    self.logger.log_error(f"Attention head pruning failed: {result['error']}")
            
            # Verify model integrity after pruning
            integrity_check = self._verify_model_integrity(pruned_model)
            if not integrity_check['valid']:
                self.logger.log_error(f"Model integrity check failed: {integrity_check['errors']}")
                return PruningResult(
                    success=False,
                    error_message=f"Model integrity compromised: {integrity_check['errors']}"
                )
            
            # Compute comprehensive metrics
            metrics = self._compute_comprehensive_pruning_metrics(model, pruned_model, config, pruning_operations)
            
            # Record pruning operation with detailed information
            self._record_pruning_operation(config, metrics, pruning_operations)
            
            # Clean up memory
            self._cleanup_pruning_resources()
            
            self.logger.log_info("Production-level structured pruning completed successfully")
            return PruningResult(
                success=True,
                pruned_model=pruned_model,
                metrics=metrics,
                warnings=validation_warnings
            )
            
        except Exception as e:
            error_msg = f"Critical error during structured pruning: {e}"
            self.logger.log_error(error_msg)
            # Attempt to recover original model state
            self._cleanup_pruning_resources()
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
    def _validate_pruning_config(self, model: torch.nn.Module, config: PruningConfig) -> List[str]:
        """Validate pruning configuration against model architecture."""
        warnings = []
        
        # Check if model has required components
        if not hasattr(model, 'text_encoder') and config.text_encoder_layers_to_remove:
            warnings.append("Model does not have text_encoder, skipping text encoder layer pruning")
        
        if not hasattr(model, 'transformer') and config.transformer_layers_to_remove:
            warnings.append("Model does not have transformer, skipping transformer layer pruning")
        
        # Validate layer indices
        if hasattr(model, 'text_encoder') and config.text_encoder_layers_to_remove:
            max_layers = len(getattr(model.text_encoder.model, 'layers', []))
            invalid_layers = [i for i in config.text_encoder_layers_to_remove if i >= max_layers]
            if invalid_layers:
                warnings.append(f"Invalid text encoder layer indices: {invalid_layers} (max: {max_layers-1})")
        
        if hasattr(model, 'transformer') and config.transformer_layers_to_remove:
            max_layers = len(getattr(model.transformer, 'transformer_blocks', []))
            invalid_layers = [i for i in config.transformer_layers_to_remove if i >= max_layers]
            if invalid_layers:
                warnings.append(f"Invalid transformer layer indices: {invalid_layers} (max: {max_layers-1})")
        
        # Validate sparsity values
        for component, sparsity in [('text_encoder', config.text_encoder_sparsity),
                                   ('transformer', config.transformer_sparsity),
                                   ('vae', config.vae_sparsity)]:
            if sparsity < 0 or sparsity > 1:
                warnings.append(f"Invalid {component} sparsity: {sparsity} (must be 0-1)")
        
        return warnings
    
    def _analyze_model_architecture(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Analyze model architecture for pruning decisions."""
        architecture_info = {
            'text_encoder': {},
            'transformer': {},
            'vae': {},
            'total_parameters': 0
        }
        
        # Analyze text encoder
        if hasattr(model, 'text_encoder'):
            text_encoder = model.text_encoder
            architecture_info['text_encoder'] = {
                'num_layers': len(getattr(text_encoder.model, 'layers', [])),
                'hidden_size': getattr(text_encoder.config, 'hidden_size', 0),
                'num_attention_heads': getattr(text_encoder.config, 'num_attention_heads', 0),
                'intermediate_size': getattr(text_encoder.config, 'intermediate_size', 0),
                'parameters': sum(p.numel() for p in text_encoder.parameters())
            }
        
        # Analyze transformer
        if hasattr(model, 'transformer'):
            transformer = model.transformer
            architecture_info['transformer'] = {
                'num_layers': len(getattr(transformer, 'transformer_blocks', [])),
                'num_attention_heads': getattr(transformer.config, 'num_attention_heads', 0),
                'attention_head_dim': getattr(transformer.config, 'attention_head_dim', 0),
                'parameters': sum(p.numel() for p in transformer.parameters())
            }
        
        # Analyze VAE
        if hasattr(model, 'vae'):
            vae = model.vae
            architecture_info['vae'] = {
                'parameters': sum(p.numel() for p in vae.parameters()),
                'latent_dim': getattr(vae.config, 'z_dim', 0)
            }
        
        architecture_info['total_parameters'] = sum(p.numel() for p in model.parameters())
        
        return architecture_info
    
    def _create_pruning_copy(self, model: torch.nn.Module) -> torch.nn.Module:
        """Create a deep copy of the model for pruning with proper memory management."""
        try:
            # Move model to CPU for copying to save GPU memory
            original_device = next(model.parameters()).device
            model_cpu = model.cpu()
            
            # Create deep copy using state_dict
            state_dict = model_cpu.state_dict()
            model_copy = copy.deepcopy(model_cpu)
            
            # Move back to original device
            model_copy = model_copy.to(original_device)
            model = model.to(original_device)
            
            # Clear cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            self.logger.log_info("Model copy created successfully for pruning")
            return model_copy
            
        except Exception as e:
            self.logger.log_error(f"Failed to create model copy: {e}")
            # Fallback to reference (not recommended for production)
            self.logger.log_warning("Using model reference instead of copy - changes will be permanent")
            return model
    
    def _prune_text_encoder_layers_advanced(self, model: torch.nn.Module, layers_to_remove: List[int], 
                                           architecture_info: Dict[str, Any]) -> Dict[str, Any]:
        """Advanced text encoder layer pruning with comprehensive error handling."""
        try:
            self.logger.log_info(f"Advanced pruning of text encoder layers: {layers_to_remove}")
            
            if not hasattr(model, 'text_encoder'):
                return {'success': False, 'error': 'Model does not have text_encoder attribute'}
            
            text_encoder = model.text_encoder
            
            if not hasattr(text_encoder, 'model') or not hasattr(text_encoder.model, 'layers'):
                return {'success': False, 'error': 'Text encoder does not have model.layers attribute'}
            
            # Validate layer indices
            original_layers = text_encoder.model.layers
            max_layer_idx = len(original_layers) - 1
            valid_layers_to_remove = [i for i in layers_to_remove if 0 <= i <= max_layer_idx]
            invalid_layers = [i for i in layers_to_remove if i not in valid_layers_to_remove]
            
            if invalid_layers:
                self.logger.log_warning(f"Invalid layer indices skipped: {invalid_layers}")
            
            if not valid_layers_to_remove:
                return {'success': True, 'layers_removed': 0, 'message': 'No valid layers to remove'}
            
            # Create new layer list with proper module handling
            new_layers = nn.ModuleList()
            removed_layer_info = []
            
            for i, layer in enumerate(original_layers):
                if i not in valid_layers_to_remove:
                    new_layers.append(layer)
                else:
                    # Store information about removed layer
                    layer_params = sum(p.numel() for p in layer.parameters())
                    removed_layer_info.append({
                        'index': i,
                        'parameters': layer_params,
                        'type': type(layer).__name__
                    })
            
            # Update the model architecture
            text_encoder.model.layers = new_layers
            
            # Update configuration to reflect new architecture
            self._update_text_encoder_config(text_encoder, len(new_layers), valid_layers_to_remove)
            
            # Update architecture info
            architecture_info['text_encoder']['num_layers'] = len(new_layers)
            architecture_info['text_encoder']['parameters'] = sum(p.numel() for p in text_encoder.parameters())
            
            self.logger.log_info(f"Text encoder layers: {len(original_layers)} → {len(new_layers)}")
            
            return {
                'success': True,
                'layers_removed': len(valid_layers_to_remove),
                'removed_layers': removed_layer_info,
                'original_count': len(original_layers),
                'new_count': len(new_layers)
            }
            
        except Exception as e:
            error_msg = f"Error pruning text encoder layers: {e}"
            self.logger.log_error(error_msg)
            return {'success': False, 'error': error_msg}
    
    def _update_text_encoder_config(self, text_encoder, new_layer_count: int, removed_layers: List[int]):
        """Update text encoder configuration after layer removal."""
        if not hasattr(text_encoder, 'config'):
            return
        
        config = text_encoder.config
        
        # Update layer count
        config.num_hidden_layers = new_layer_count
        
        # Update layer-dependent configurations
        if hasattr(config, 'layer_types') and config.layer_types:
            new_layer_types = []
            for i, layer_type in enumerate(config.layer_types):
                if i not in removed_layers:
                    new_layer_types.append(layer_type)
            config.layer_types = new_layer_types
        
        # Update any other layer-dependent attributes
        for attr_name in ['num_layers', 'n_layers', 'num_hidden_layers']:
            if hasattr(config, attr_name):
                setattr(config, attr_name, new_layer_count)
    
    def _prune_transformer_layers_advanced(self, model: torch.nn.Module, layers_to_remove: List[int], 
                                          architecture_info: Dict[str, Any]) -> Dict[str, Any]:
        """Advanced transformer layer pruning with comprehensive error handling."""
        try:
            self.logger.log_info(f"Advanced pruning of transformer layers: {layers_to_remove}")
            
            if not hasattr(model, 'transformer'):
                return {'success': False, 'error': 'Model does not have transformer attribute'}
            
            transformer = model.transformer
            
            # Access transformer blocks
            if not hasattr(transformer, 'transformer_blocks'):
                return {'success': False, 'error': 'Transformer does not have transformer_blocks attribute'}
            
            original_blocks = transformer.transformer_blocks
            
            # Validate layer indices
            max_layer_idx = len(original_blocks) - 1
            valid_layers_to_remove = [i for i in layers_to_remove if 0 <= i <= max_layer_idx]
            invalid_layers = [i for i in layers_to_remove if i not in valid_layers_to_remove]
            
            if invalid_layers:
                self.logger.log_warning(f"Invalid transformer layer indices skipped: {invalid_layers}")
            
            if not valid_layers_to_remove:
                return {'success': True, 'layers_removed': 0, 'message': 'No valid transformer layers to remove'}
            
            # Create new block list with proper module handling
            new_blocks = nn.ModuleList()
            removed_block_info = []
            
            for i, block in enumerate(original_blocks):
                if i not in valid_layers_to_remove:
                    new_blocks.append(block)
                else:
                    # Store information about removed block
                    block_params = sum(p.numel() for p in block.parameters())
                    removed_block_info.append({
                        'index': i,
                        'parameters': block_params,
                        'type': type(block).__name__
                    })
            
            # Update the transformer architecture
            transformer.transformer_blocks = new_blocks
            
            # Update configuration
            self._update_transformer_config(transformer, len(new_blocks), valid_layers_to_remove)
            
            # Update architecture info
            architecture_info['transformer']['num_layers'] = len(new_blocks)
            architecture_info['transformer']['parameters'] = sum(p.numel() for p in transformer.parameters())
            
            self.logger.log_info(f"Transformer layers: {len(original_blocks)} → {len(new_blocks)}")
            
            return {
                'success': True,
                'layers_removed': len(valid_layers_to_remove),
                'removed_blocks': removed_block_info,
                'original_count': len(original_blocks),
                'new_count': len(new_blocks)
            }
            
        except Exception as e:
            error_msg = f"Error pruning transformer layers: {e}"
            self.logger.log_error(error_msg)
            return {'success': False, 'error': error_msg}
    
    def _update_transformer_config(self, transformer, new_layer_count: int, removed_layers: List[int]):
        """Update transformer configuration after layer removal."""
        if not hasattr(transformer, 'config'):
            return
        
        config = transformer.config
        
        # Update layer count
        config.num_layers = new_layer_count
        
        # Update any other layer-dependent attributes
        for attr_name in ['n_layers', 'num_hidden_layers', 'num_transformer_layers']:
            if hasattr(config, attr_name):
                setattr(config, attr_name, new_layer_count)
    
    def _prune_attention_heads_advanced(self, model: torch.nn.Module, heads_to_remove: Dict[int, List[int]], 
                                       architecture_info: Dict[str, Any]) -> Dict[str, Any]:
        """Advanced attention head pruning with comprehensive error handling."""
        try:
            self.logger.log_info(f"Advanced pruning of attention heads: {heads_to_remove}")
            
            total_heads_removed = 0
            pruning_results = {}
            
            # Prune text encoder attention heads
            if hasattr(model, 'text_encoder'):
                text_encoder_result = self._prune_text_encoder_heads_advanced(
                    model.text_encoder, heads_to_remove, architecture_info
                )
                pruning_results['text_encoder'] = text_encoder_result
                if text_encoder_result['success']:
                    total_heads_removed += text_encoder_result['heads_removed']
            
            # Prune transformer attention heads
            if hasattr(model, 'transformer'):
                transformer_result = self._prune_transformer_heads_advanced(
                    model.transformer, heads_to_remove, architecture_info
                )
                pruning_results['transformer'] = transformer_result
                if transformer_result['success']:
                    total_heads_removed += transformer_result['heads_removed']
            
            return {
                'success': True,
                'total_heads_removed': total_heads_removed,
                'component_results': pruning_results
            }
            
        except Exception as e:
            error_msg = f"Error pruning attention heads: {e}"
            self.logger.log_error(error_msg)
            return {'success': False, 'error': error_msg}
    
    
    def _prune_text_encoder_heads_advanced(self, text_encoder, heads_to_remove: Dict[int, List[int]], 
                                          architecture_info: Dict[str, Any]) -> Dict[str, Any]:
        """Advanced text encoder attention head pruning."""
        try:
            if not hasattr(text_encoder, 'model') or not hasattr(text_encoder.model, 'layers'):
                return {'success': False, 'error': 'Text encoder does not have model.layers'}
            
            total_heads_removed = 0
            layer_results = {}
            
            for layer_idx, heads_to_remove_in_layer in heads_to_remove.items():
                if layer_idx >= len(text_encoder.model.layers):
                    continue
                
                layer = text_encoder.model.layers[layer_idx]
                if not hasattr(layer, 'self_attn'):
                    continue
                
                result = self._prune_attention_heads_in_layer_advanced(
                    layer.self_attn, heads_to_remove_in_layer, text_encoder.config
                )
                
                if result['success']:
                    total_heads_removed += result['heads_removed']
                    layer_results[layer_idx] = result
            
            return {
                'success': True,
                'heads_removed': total_heads_removed,
                'layer_results': layer_results
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Text encoder head pruning error: {e}'}
    
    def _prune_transformer_heads_advanced(self, transformer, heads_to_remove: Dict[int, List[int]], 
                                         architecture_info: Dict[str, Any]) -> Dict[str, Any]:
        """Advanced transformer attention head pruning."""
        try:
            if not hasattr(transformer, 'transformer_blocks'):
                return {'success': False, 'error': 'Transformer does not have transformer_blocks'}
            
            total_heads_removed = 0
            layer_results = {}
            
            for layer_idx, heads_to_remove_in_layer in heads_to_remove.items():
                if layer_idx >= len(transformer.transformer_blocks):
                    continue
                
                block = transformer.transformer_blocks[layer_idx]
                if not hasattr(block, 'attn1'):
                    continue
                
                result = self._prune_attention_heads_in_layer_advanced(
                    block.attn1, heads_to_remove_in_layer, transformer.config
                )
                
                if result['success']:
                    total_heads_removed += result['heads_removed']
                    layer_results[layer_idx] = result
            
            return {
                'success': True,
                'heads_removed': total_heads_removed,
                'layer_results': layer_results
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Transformer head pruning error: {e}'}
    
    def _prune_attention_heads_in_layer_advanced(self, attention_module, heads_to_remove: List[int], 
                                                config) -> Dict[str, Any]:
        """Advanced attention head pruning in a single layer."""
        try:
            if not heads_to_remove:
                return {'success': True, 'heads_removed': 0}
            
            num_heads = getattr(config, 'num_attention_heads', 0)
            if num_heads == 0:
                return {'success': False, 'error': 'No attention heads found in config'}
            
            # Validate head indices
            valid_heads = [h for h in heads_to_remove if 0 <= h < num_heads]
            if not valid_heads:
                return {'success': True, 'heads_removed': 0, 'message': 'No valid heads to remove'}
            
            head_dim = getattr(config, 'attention_head_dim', 0)
            if head_dim == 0:
                head_dim = getattr(config, 'hidden_size', 0) // num_heads
            
            heads_removed = 0
            
            # Remove heads from all projection matrices
            for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                if hasattr(attention_module, proj_name):
                    proj = getattr(attention_module, proj_name)
                    result = self._remove_heads_from_projection_advanced(
                        proj, valid_heads, num_heads, head_dim
                    )
                    if result['success']:
                        heads_removed = max(heads_removed, result['heads_removed'])
            
            # Update config
            new_num_heads = num_heads - len(valid_heads)
            if hasattr(config, 'num_attention_heads'):
                config.num_attention_heads = new_num_heads
            
            return {
                'success': True,
                'heads_removed': len(valid_heads),
                'original_heads': num_heads,
                'new_heads': new_num_heads
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Layer head pruning error: {e}'}
    
    def _remove_heads_from_projection_advanced(self, projection, heads_to_remove: List[int], 
                                              num_heads: int, head_dim: int) -> Dict[str, Any]:
        """Advanced head removal from projection matrix."""
        try:
            if not hasattr(projection, 'weight'):
                return {'success': False, 'error': 'Projection has no weight attribute'}
            
            weight = projection.weight.data
            bias = projection.bias.data if hasattr(projection, 'bias') and projection.bias is not None else None
            
            # Determine projection type
            is_output_proj = projection.weight.shape[0] > projection.weight.shape[1]
            
            if is_output_proj:
                # Output projection: remove rows
                keep_indices = []
                for head_idx in range(num_heads):
                    if head_idx not in heads_to_remove:
                        start_idx = head_idx * head_dim
                        end_idx = (head_idx + 1) * head_dim
                        keep_indices.extend(range(start_idx, end_idx))
                
                new_weight = weight[keep_indices, :].clone()
                projection.weight = nn.Parameter(new_weight)
                
                if bias is not None:
                    new_bias = bias[keep_indices].clone()
                    projection.bias = nn.Parameter(new_bias)
            else:
                # Input projection: remove columns
                keep_indices = []
                for head_idx in range(num_heads):
                    if head_idx not in heads_to_remove:
                        start_idx = head_idx * head_dim
                        end_idx = (head_idx + 1) * head_dim
                        keep_indices.extend(range(start_idx, end_idx))
                
                new_weight = weight[:, keep_indices].clone()
                projection.weight = nn.Parameter(new_weight)
            
            return {
                'success': True,
                'heads_removed': len(heads_to_remove),
                'projection_type': 'output' if is_output_proj else 'input'
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Projection pruning error: {e}'}
    
    def _verify_model_integrity(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Verify model integrity after pruning."""
        try:
            errors = []
            warnings = []
            
            # Check if model can be moved to device
            try:
                original_device = next(model.parameters()).device
                model.cpu()
                model.to(original_device)
            except Exception as e:
                errors.append(f"Device movement failed: {e}")
            
            # Check parameter counts
            total_params = sum(p.numel() for p in model.parameters())
            if total_params == 0:
                errors.append("Model has no parameters")
            
            # Check for NaN or Inf values
            for name, param in model.named_parameters():
                if torch.isnan(param).any():
                    errors.append(f"NaN values found in {name}")
                if torch.isinf(param).any():
                    errors.append(f"Inf values found in {name}")
            
            # Check text encoder integrity
            if hasattr(model, 'text_encoder'):
                text_encoder = model.text_encoder
                if hasattr(text_encoder, 'model') and hasattr(text_encoder.model, 'layers'):
                    if len(text_encoder.model.layers) == 0:
                        errors.append("Text encoder has no layers")
            
            # Check transformer integrity
            if hasattr(model, 'transformer'):
                transformer = model.transformer
                if hasattr(transformer, 'transformer_blocks'):
                    if len(transformer.transformer_blocks) == 0:
                        errors.append("Transformer has no blocks")
            
            return {
                'valid': len(errors) == 0,
                'errors': errors,
                'warnings': warnings
            }
            
        except Exception as e:
            return {
                'valid': False,
                'errors': [f"Integrity check failed: {e}"],
                'warnings': []
            }
    
    def _compute_comprehensive_pruning_metrics(self, original_model: torch.nn.Module, 
                                             pruned_model: torch.nn.Module, 
                                             config: PruningConfig,
                                             pruning_operations: List[Tuple[str, Dict[str, Any]]]) -> PruningMetrics:
        """Compute comprehensive pruning metrics."""
        try:
            # Count parameters
            original_params = sum(p.numel() for p in original_model.parameters())
            pruned_params = sum(p.numel() for p in pruned_model.parameters())
            
            # Estimate memory usage
            original_memory = original_params * 2 / (1024**3)  # float16
            pruned_memory = pruned_params * 2 / (1024**3)
            
            # Compute reductions
            param_reduction = (original_params - pruned_params) / original_params if original_params > 0 else 0
            memory_reduction = (original_memory - pruned_memory) / original_memory if original_memory > 0 else 0
            
            # Count removed components from operations
            layers_removed = 0
            heads_removed = 0
            
            for op_name, op_result in pruning_operations:
                if op_name == 'text_encoder_layers' and op_result['success']:
                    layers_removed += op_result['layers_removed']
                elif op_name == 'transformer_layers' and op_result['success']:
                    layers_removed += op_result['layers_removed']
                elif op_name == 'attention_heads' and op_result['success']:
                    heads_removed += op_result['total_heads_removed']
            
            # Compute average sparsity
            avg_sparsity = (config.text_encoder_sparsity + config.transformer_sparsity + config.vae_sparsity) / 3
            
            return PruningMetrics(
                original_parameters=original_params,
                pruned_parameters=pruned_params,
                parameter_reduction=param_reduction,
                original_memory_gb=original_memory,
                pruned_memory_gb=pruned_memory,
                memory_reduction=memory_reduction,
                inference_time_seconds=0.0,  # Would need actual measurement
                memory_peak_gb=0.0,  # Would need actual measurement
                quality_score=1.0,  # Would need actual evaluation
                layers_removed=layers_removed,
                attention_heads_removed=heads_removed,
                sparsity_applied=avg_sparsity
            )
            
        except Exception as e:
            self.logger.log_error(f"Error computing metrics: {e}")
            # Return basic metrics
            return PruningMetrics(
                original_parameters=0,
                pruned_parameters=0,
                parameter_reduction=0.0,
                original_memory_gb=0.0,
                pruned_memory_gb=0.0,
                memory_reduction=0.0,
                inference_time_seconds=0.0,
                memory_peak_gb=0.0,
                quality_score=0.0,
                layers_removed=0,
                attention_heads_removed=0,
                sparsity_applied=0.0
            )
    
    def _record_pruning_operation(self, config: PruningConfig, metrics: PruningMetrics, 
                                 pruning_operations: List[Tuple[str, Dict[str, Any]]]):
        """Record detailed pruning operation information."""
        operation_record = {
            'config': config.to_dict(),
            'metrics': metrics.to_dict(),
            'operations': pruning_operations,
            'timestamp': torch.cuda.Event(enable_timing=True).elapsed_time(torch.cuda.Event(enable_timing=True)),
            'device': str(self.device)
        }
        
        self.pruning_history.append(operation_record)
    
    def _cleanup_pruning_resources(self):
        """Clean up resources used during pruning."""
        try:
            # Clear caches
            self._model_architecture_cache.clear()
            self._importance_scores_cache.clear()
            
            # Force garbage collection
            gc.collect()
            
            # Clear CUDA cache if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
        except Exception as e:
            self.logger.log_warning(f"Error during cleanup: {e}")
    
    def get_pruning_history(self) -> List[Dict[str, Any]]:
        """Get history of pruning operations."""
        return self.pruning_history.copy()
    
    def clear_pruning_history(self):
        """Clear pruning history."""
        self.pruning_history.clear()
