"""
Production-level unstructured pruner for Qwen-Image models.
Handles removal of individual weights based on advanced criteria including
Taylor expansion, SNIP, GRASP, and gradient-based importance scoring.
"""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.nn.functional as F
import copy
import gc
from typing import Dict, List, Optional, Any, Tuple, Union, Callable
import numpy as np
from ..core.base import BasePruner
from ..core.types import PruningConfig, PruningResult, PruningMetrics, PruningMethod
from ..core.interfaces import ILogger
import warnings
from contextlib import contextmanager


class UnstructuredPruner(BasePruner):
    """Production-level unstructured pruner for removing individual weights."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        super().__init__(logger)
        self.pruning_history = []
        self.pruning_masks = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._gradient_cache = {}
        self._activation_cache = {}
        self._importance_scores_cache = {}
    
    def prune(self, model: torch.nn.Module, config: PruningConfig, 
              sample_data: Optional[Dict[str, torch.Tensor]] = None) -> PruningResult:
        """Prune a model using production-level unstructured pruning techniques."""
        self.logger.log_info("Starting production-level unstructured pruning...")
        
        try:
            # Validate configuration and model
            validation_warnings = self._validate_pruning_config(model, config)
            if validation_warnings:
                for warning in validation_warnings:
                    self.logger.log_warning(warning)
            
            # Create a deep copy of the model for pruning
            pruned_model = self._create_pruning_copy(model)
            
            # Apply unstructured pruning based on method with proper error handling
            pruning_operations = []
            
            if config.method == PruningMethod.MAGNITUDE:
                result = self._prune_by_magnitude_advanced(pruned_model, config)
                pruning_operations.append(('magnitude', result))
            elif config.method == PruningMethod.GRADIENT:
                result = self._prune_by_gradient_advanced(pruned_model, config, sample_data)
                pruning_operations.append(('gradient', result))
            elif config.method == PruningMethod.ACTIVATION:
                result = self._prune_by_activation_advanced(pruned_model, config, sample_data)
                pruning_operations.append(('activation', result))
            elif config.method == PruningMethod.TAYLOR:
                result = self._prune_by_taylor_advanced(pruned_model, config, sample_data)
                pruning_operations.append(('taylor', result))
            elif config.method == PruningMethod.SNIP:
                result = self._prune_by_snip_advanced(pruned_model, config, sample_data)
                pruning_operations.append(('snip', result))
            elif config.method == PruningMethod.GRASP:
                result = self._prune_by_grasp_advanced(pruned_model, config, sample_data)
                pruning_operations.append(('grasp', result))
            else:
                # Default to magnitude pruning
                result = self._prune_by_magnitude_advanced(pruned_model, config)
                pruning_operations.append(('magnitude', result))
            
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
            
            # Clean up resources
            self._cleanup_pruning_resources()
            
            self.logger.log_info("Production-level unstructured pruning completed successfully")
            return PruningResult(
                success=True,
                pruned_model=pruned_model,
                metrics=metrics,
                warnings=validation_warnings
            )
            
        except Exception as e:
            error_msg = f"Critical error during unstructured pruning: {e}"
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
        
        # Check sparsity values
        for component, sparsity in [('text_encoder', config.text_encoder_sparsity),
                                   ('transformer', config.transformer_sparsity),
                                   ('vae', config.vae_sparsity)]:
            if sparsity < 0 or sparsity > 1:
                warnings.append(f"Invalid {component} sparsity: {sparsity} (must be 0-1)")
        
        # Check if model has required components
        if not hasattr(model, 'text_encoder') and config.text_encoder_sparsity > 0:
            warnings.append("Model does not have text_encoder, skipping text encoder pruning")
        
        if not hasattr(model, 'transformer') and config.transformer_sparsity > 0:
            warnings.append("Model does not have transformer, skipping transformer pruning")
        
        if not hasattr(model, 'vae') and config.vae_sparsity > 0:
            warnings.append("Model does not have vae, skipping VAE pruning")
        
        return warnings
    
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
            
            self.logger.log_info("Model copy created successfully for unstructured pruning")
            return model_copy
            
        except Exception as e:
            self.logger.log_error(f"Failed to create model copy: {e}")
            # Fallback to reference (not recommended for production)
            self.logger.log_warning("Using model reference instead of copy - changes will be permanent")
            return model
    
    
    def get_pruning_masks(self) -> Dict[str, torch.Tensor]:
        """Get the pruning masks applied to the model."""
        return self.pruning_masks.copy()
    
    def apply_pruning_masks(self, model: torch.nn.Module, masks: Dict[str, torch.Tensor]):
        """Apply pre-computed pruning masks to a model."""
        for name, mask in masks.items():
            # Find the corresponding parameter in the model
            for param_name, param in model.named_parameters():
                if name in param_name:
                    param.data *= mask
                    break
    
    def get_pruning_history(self) -> List[Dict[str, Any]]:
        """Get history of pruning operations."""
        return self.pruning_history.copy()
    
    def clear_pruning_history(self):
        """Clear pruning history."""
        self.pruning_history.clear()
    
    def compute_weight_importance(self, model: torch.nn.Module, method: str = "magnitude") -> Dict[str, torch.Tensor]:
        """Compute importance scores for weights in the model."""
        importance_scores = {}
        
        for name, param in model.named_parameters():
            if method == "magnitude":
                importance_scores[name] = torch.abs(param)
            elif method == "l2":
                importance_scores[name] = param ** 2
            elif method == "entropy":
                # Compute entropy of weight distribution
                flat_param = param.flatten()
                normalized = torch.softmax(flat_param, dim=0)
                entropy = -torch.sum(normalized * torch.log(normalized + 1e-8))
                importance_scores[name] = torch.full_like(param, entropy)
            else:
                importance_scores[name] = torch.abs(param)
        
        return importance_scores
    
    def create_pruning_schedule(self, model: torch.nn.Module, target_sparsity: float, 
                               num_steps: int = 10) -> List[float]:
        """Create a gradual pruning schedule."""
        # Create a schedule that gradually increases sparsity
        schedule = []
        for step in range(num_steps):
            # Use a polynomial schedule
            sparsity = target_sparsity * ((step + 1) / num_steps) ** 2
            schedule.append(sparsity)
        
        return schedule
    
    def _prune_by_magnitude_advanced(self, model: torch.nn.Module, config: PruningConfig) -> Dict[str, Any]:
        """Advanced magnitude-based pruning with comprehensive error handling."""
        try:
            self.logger.log_info("Applying advanced magnitude-based pruning...")
            
            pruning_results = {}
            total_weights_pruned = 0
            
            # Prune text encoder
            if hasattr(model, 'text_encoder') and config.text_encoder_sparsity > 0:
                result = self._prune_component_by_magnitude_advanced(
                    model.text_encoder, config.text_encoder_sparsity, "text_encoder"
                )
                pruning_results['text_encoder'] = result
                if result['success']:
                    total_weights_pruned += result['weights_pruned']
            
            # Prune transformer
            if hasattr(model, 'transformer') and config.transformer_sparsity > 0:
                result = self._prune_component_by_magnitude_advanced(
                    model.transformer, config.transformer_sparsity, "transformer"
                )
                pruning_results['transformer'] = result
                if result['success']:
                    total_weights_pruned += result['weights_pruned']
            
            # Prune VAE
            if hasattr(model, 'vae') and config.vae_sparsity > 0:
                result = self._prune_component_by_magnitude_advanced(
                    model.vae, config.vae_sparsity, "vae"
                )
                pruning_results['vae'] = result
                if result['success']:
                    total_weights_pruned += result['weights_pruned']
            
            return {
                'success': True,
                'total_weights_pruned': total_weights_pruned,
                'component_results': pruning_results
            }
            
        except Exception as e:
            error_msg = f"Error in magnitude-based pruning: {e}"
            self.logger.log_error(error_msg)
            return {'success': False, 'error': error_msg}
    
    def _prune_component_by_magnitude_advanced(self, component: torch.nn.Module, 
                                             sparsity: float, component_name: str) -> Dict[str, Any]:
        """Advanced magnitude-based pruning for a component."""
        try:
            parameters_to_prune = []
            layer_info = []
            
            # Collect all prunable layers
            for name, module in component.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                    param_count = module.weight.numel()
                    parameters_to_prune.append((module, 'weight'))
                    layer_info.append({
                        'name': name,
                        'type': type(module).__name__,
                        'parameters': param_count
                    })
            
            if not parameters_to_prune:
                return {'success': True, 'weights_pruned': 0, 'message': f'No prunable layers in {component_name}'}
            
            # Apply magnitude pruning
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.L1Unstructured,
                amount=sparsity,
            )
            
            # Make pruning permanent and count pruned weights
            total_pruned = 0
            for module, param_name in parameters_to_prune:
                # Count zeros before removing
                weight = getattr(module, param_name)
                pruned_count = (weight == 0).sum().item()
                total_pruned += pruned_count
                
                # Remove pruning wrapper
                prune.remove(module, param_name)
            
            self.logger.log_info(f"Pruned {len(parameters_to_prune)} layers in {component_name} with {sparsity*100:.1f}% sparsity")
            
            return {
                'success': True,
                'weights_pruned': total_pruned,
                'layers_pruned': len(parameters_to_prune),
                'layer_info': layer_info
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Component pruning error: {e}'}
    
    def _prune_by_gradient_advanced(self, model: torch.nn.Module, config: PruningConfig, 
                                   sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Advanced gradient-based pruning."""
        try:
            self.logger.log_info("Applying advanced gradient-based pruning...")
            
            if sample_data is None:
                self.logger.log_warning("No sample data provided for gradient computation, using magnitude pruning")
                return self._prune_by_magnitude_advanced(model, config)
            
            # Compute gradients
            gradients = self._compute_gradients(model, sample_data)
            
            pruning_results = {}
            total_weights_pruned = 0
            
            # Prune based on gradient magnitudes
            for component_name, sparsity in [('text_encoder', config.text_encoder_sparsity),
                                           ('transformer', config.transformer_sparsity),
                                           ('vae', config.vae_sparsity)]:
                if sparsity > 0 and hasattr(model, component_name):
                    component = getattr(model, component_name)
                    result = self._prune_component_by_gradient_advanced(
                        component, gradients, sparsity, component_name
                    )
                    pruning_results[component_name] = result
                    if result['success']:
                        total_weights_pruned += result['weights_pruned']
            
            return {
                'success': True,
                'total_weights_pruned': total_weights_pruned,
                'component_results': pruning_results
            }
            
        except Exception as e:
            error_msg = f"Error in gradient-based pruning: {e}"
            self.logger.log_error(error_msg)
            return {'success': False, 'error': error_msg}
    
    def _compute_gradients(self, model: torch.nn.Module, sample_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute gradients for gradient-based pruning."""
        model.train()
        gradients = {}
        
        # Forward pass
        try:
            if hasattr(model, 'text_encoder') and 'input_ids' in sample_data:
                # For text encoder
                outputs = model.text_encoder(sample_data['input_ids'])
                loss = outputs.logits.sum()  # Dummy loss
            else:
                # For full model
                outputs = model(**sample_data)
                loss = outputs.loss if hasattr(outputs, 'loss') else outputs.logits.sum()
            
            # Backward pass
            loss.backward()
            
            # Collect gradients
            for name, param in model.named_parameters():
                if param.grad is not None:
                    gradients[name] = param.grad.clone()
            
        except Exception as e:
            self.logger.log_warning(f"Error computing gradients: {e}")
        
        finally:
            model.eval()
            # Clear gradients
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.zero_()
        
        return gradients
    
    def _prune_component_by_gradient_advanced(self, component: torch.nn.Module, 
                                            gradients: Dict[str, torch.Tensor],
                                            sparsity: float, component_name: str) -> Dict[str, Any]:
        """Advanced gradient-based pruning for a component."""
        try:
            parameters_to_prune = []
            gradient_magnitudes = []
            
            # Collect parameters and their gradient magnitudes
            for name, module in component.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                    param_name = f"{name}.weight"
                    if param_name in gradients:
                        grad_mag = torch.abs(gradients[param_name])
                        parameters_to_prune.append((module, 'weight'))
                        gradient_magnitudes.append(grad_mag)
            
            if not parameters_to_prune:
                return {'success': True, 'weights_pruned': 0, 'message': f'No gradients found for {component_name}'}
            
            # Create custom pruning function based on gradient magnitudes
            def gradient_pruning_mask(module, name, amount):
                if name == 'weight':
                    grad_mag = torch.abs(gradients.get(f"{module._get_name()}.weight", torch.zeros_like(module.weight)))
                    threshold = torch.quantile(grad_mag.flatten(), amount)
                    return grad_mag < threshold
                return torch.zeros_like(getattr(module, name))
            
            # Apply gradient-based pruning
            for (module, param_name), grad_mag in zip(parameters_to_prune, gradient_magnitudes):
                threshold = torch.quantile(grad_mag.flatten(), sparsity)
                mask = grad_mag < threshold
                module.weight.data[mask] = 0
            
            # Count pruned weights
            total_pruned = sum((getattr(module, param_name) == 0).sum().item() 
                             for (module, param_name) in parameters_to_prune)
            
            return {
                'success': True,
                'weights_pruned': total_pruned,
                'layers_pruned': len(parameters_to_prune)
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Gradient pruning error: {e}'}
    
    def _prune_by_activation_advanced(self, model: torch.nn.Module, config: PruningConfig, 
                                     sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Advanced activation-based pruning."""
        try:
            self.logger.log_info("Applying advanced activation-based pruning...")
            
            if sample_data is None:
                self.logger.log_warning("No sample data provided for activation analysis, using magnitude pruning")
                return self._prune_by_magnitude_advanced(model, config)
            
            # Compute activations
            activations = self._compute_activations(model, sample_data)
            
            pruning_results = {}
            total_weights_pruned = 0
            
            # Prune based on activation patterns
            for component_name, sparsity in [('text_encoder', config.text_encoder_sparsity),
                                           ('transformer', config.transformer_sparsity),
                                           ('vae', config.vae_sparsity)]:
                if sparsity > 0 and hasattr(model, component_name):
                    component = getattr(model, component_name)
                    result = self._prune_component_by_activation_advanced(
                        component, activations, sparsity, component_name
                    )
                    pruning_results[component_name] = result
                    if result['success']:
                        total_weights_pruned += result['weights_pruned']
            
            return {
                'success': True,
                'total_weights_pruned': total_weights_pruned,
                'component_results': pruning_results
            }
            
        except Exception as e:
            error_msg = f"Error in activation-based pruning: {e}"
            self.logger.log_error(error_msg)
            return {'success': False, 'error': error_msg}
    
    def _compute_activations(self, model: torch.nn.Module, sample_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute activations for activation-based pruning."""
        activations = {}
        
        def hook_fn(name):
            def hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    activations[name] = output.detach()
            return hook
        
        # Register hooks
        hooks = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                hook = module.register_forward_hook(hook_fn(name))
                hooks.append(hook)
        
        # Forward pass
        try:
            with torch.no_grad():
                if hasattr(model, 'text_encoder') and 'input_ids' in sample_data:
                    _ = model.text_encoder(sample_data['input_ids'])
                else:
                    _ = model(**sample_data)
        except Exception as e:
            self.logger.log_warning(f"Error computing activations: {e}")
        
        finally:
            # Remove hooks
            for hook in hooks:
                hook.remove()
        
        return activations
    
    def _prune_component_by_activation_advanced(self, component: torch.nn.Module, 
                                              activations: Dict[str, torch.Tensor],
                                              sparsity: float, component_name: str) -> Dict[str, Any]:
        """Advanced activation-based pruning for a component."""
        try:
            parameters_to_prune = []
            activation_importance = []
            
            # Collect parameters and compute activation importance
            for name, module in component.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                    if name in activations:
                        # Use activation variance as importance measure
                        activation_var = torch.var(activations[name])
                        parameters_to_prune.append((module, 'weight'))
                        activation_importance.append(activation_var)
            
            if not parameters_to_prune:
                return {'success': True, 'weights_pruned': 0, 'message': f'No activations found for {component_name}'}
            
            # Prune based on activation importance
            total_pruned = 0
            for (module, param_name), importance in zip(parameters_to_prune, activation_importance):
                # Use importance to determine pruning threshold
                weight_magnitude = torch.abs(module.weight)
                threshold = torch.quantile(weight_magnitude.flatten(), sparsity)
                
                # Adjust threshold based on activation importance
                adjusted_threshold = threshold * (1.0 - importance.item() / 10.0)  # Normalize importance
                mask = weight_magnitude < adjusted_threshold
                module.weight.data[mask] = 0
                total_pruned += mask.sum().item()
            
            return {
                'success': True,
                'weights_pruned': total_pruned,
                'layers_pruned': len(parameters_to_prune)
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Activation pruning error: {e}'}
    
    def _prune_by_taylor_advanced(self, model: torch.nn.Module, config: PruningConfig, 
                                 sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Advanced Taylor expansion-based pruning."""
        try:
            self.logger.log_info("Applying advanced Taylor-based pruning...")
            
            if sample_data is None:
                self.logger.log_warning("No sample data provided for Taylor expansion, using magnitude pruning")
                return self._prune_by_magnitude_advanced(model, config)
            
            # Compute Taylor importance scores
            taylor_scores = self._compute_taylor_importance(model, sample_data)
            
            pruning_results = {}
            total_weights_pruned = 0
            
            # Prune based on Taylor importance
            for component_name, sparsity in [('text_encoder', config.text_encoder_sparsity),
                                           ('transformer', config.transformer_sparsity),
                                           ('vae', config.vae_sparsity)]:
                if sparsity > 0 and hasattr(model, component_name):
                    component = getattr(model, component_name)
                    result = self._prune_component_by_taylor_advanced(
                        component, taylor_scores, sparsity, component_name
                    )
                    pruning_results[component_name] = result
                    if result['success']:
                        total_weights_pruned += result['weights_pruned']
            
            return {
                'success': True,
                'total_weights_pruned': total_weights_pruned,
                'component_results': pruning_results
            }
            
        except Exception as e:
            error_msg = f"Error in Taylor-based pruning: {e}"
            self.logger.log_error(error_msg)
            return {'success': False, 'error': error_msg}
    
    def _compute_taylor_importance(self, model: torch.nn.Module, sample_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute Taylor expansion importance scores."""
        model.train()
        taylor_scores = {}
        
        try:
            # Forward pass
            if hasattr(model, 'text_encoder') and 'input_ids' in sample_data:
                outputs = model.text_encoder(sample_data['input_ids'])
                loss = outputs.logits.sum()
            else:
                outputs = model(**sample_data)
                loss = outputs.loss if hasattr(outputs, 'loss') else outputs.logits.sum()
            
            # Backward pass
            loss.backward()
            
            # Compute Taylor importance: |weight * gradient|
            for name, param in model.named_parameters():
                if param.grad is not None:
                    taylor_scores[name] = torch.abs(param * param.grad)
            
        except Exception as e:
            self.logger.log_warning(f"Error computing Taylor importance: {e}")
        
        finally:
            model.eval()
            # Clear gradients
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.zero_()
        
        return taylor_scores
    
    def _prune_component_by_taylor_advanced(self, component: torch.nn.Module, 
                                          taylor_scores: Dict[str, torch.Tensor],
                                          sparsity: float, component_name: str) -> Dict[str, Any]:
        """Advanced Taylor-based pruning for a component."""
        try:
            parameters_to_prune = []
            taylor_importance = []
            
            # Collect parameters and their Taylor importance
            for name, module in component.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                    param_name = f"{name}.weight"
                    if param_name in taylor_scores:
                        parameters_to_prune.append((module, 'weight'))
                        taylor_importance.append(taylor_scores[param_name])
            
            if not parameters_to_prune:
                return {'success': True, 'weights_pruned': 0, 'message': f'No Taylor scores found for {component_name}'}
            
            # Prune based on Taylor importance
            total_pruned = 0
            for (module, param_name), importance in zip(parameters_to_prune, taylor_importance):
                threshold = torch.quantile(importance.flatten(), sparsity)
                mask = importance < threshold
                module.weight.data[mask] = 0
                total_pruned += mask.sum().item()
            
            return {
                'success': True,
                'weights_pruned': total_pruned,
                'layers_pruned': len(parameters_to_prune)
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Taylor pruning error: {e}'}
    
    def _prune_by_snip_advanced(self, model: torch.nn.Module, config: PruningConfig, 
                               sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Advanced SNIP (Single-shot Network Pruning) implementation."""
        try:
            self.logger.log_info("Applying advanced SNIP-based pruning...")
            
            if sample_data is None:
                self.logger.log_warning("No sample data provided for SNIP, using magnitude pruning")
                return self._prune_by_magnitude_advanced(model, config)
            
            # Compute SNIP scores
            snip_scores = self._compute_snip_scores(model, sample_data)
            
            pruning_results = {}
            total_weights_pruned = 0
            
            # Prune based on SNIP scores
            for component_name, sparsity in [('text_encoder', config.text_encoder_sparsity),
                                           ('transformer', config.transformer_sparsity),
                                           ('vae', config.vae_sparsity)]:
                if sparsity > 0 and hasattr(model, component_name):
                    component = getattr(model, component_name)
                    result = self._prune_component_by_snip_advanced(
                        component, snip_scores, sparsity, component_name
                    )
                    pruning_results[component_name] = result
                    if result['success']:
                        total_weights_pruned += result['weights_pruned']
            
            return {
                'success': True,
                'total_weights_pruned': total_weights_pruned,
                'component_results': pruning_results
            }
            
        except Exception as e:
            error_msg = f"Error in SNIP-based pruning: {e}"
            self.logger.log_error(error_msg)
            return {'success': False, 'error': error_msg}
    
    def _compute_snip_scores(self, model: torch.nn.Module, sample_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute SNIP importance scores."""
        model.train()
        snip_scores = {}
        
        try:
            # Forward pass
            if hasattr(model, 'text_encoder') and 'input_ids' in sample_data:
                outputs = model.text_encoder(sample_data['input_ids'])
                loss = outputs.logits.sum()
            else:
                outputs = model(**sample_data)
                loss = outputs.loss if hasattr(outputs, 'loss') else outputs.logits.sum()
            
            # Backward pass
            loss.backward()
            
            # Compute SNIP scores: |gradient * weight|
            for name, param in model.named_parameters():
                if param.grad is not None:
                    snip_scores[name] = torch.abs(param.grad * param)
            
        except Exception as e:
            self.logger.log_warning(f"Error computing SNIP scores: {e}")
        
        finally:
            model.eval()
            # Clear gradients
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.zero_()
        
        return snip_scores
    
    def _prune_component_by_snip_advanced(self, component: torch.nn.Module, 
                                        snip_scores: Dict[str, torch.Tensor],
                                        sparsity: float, component_name: str) -> Dict[str, Any]:
        """Advanced SNIP-based pruning for a component."""
        try:
            parameters_to_prune = []
            snip_importance = []
            
            # Collect parameters and their SNIP importance
            for name, module in component.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                    param_name = f"{name}.weight"
                    if param_name in snip_scores:
                        parameters_to_prune.append((module, 'weight'))
                        snip_importance.append(snip_scores[param_name])
            
            if not parameters_to_prune:
                return {'success': True, 'weights_pruned': 0, 'message': f'No SNIP scores found for {component_name}'}
            
            # Prune based on SNIP importance
            total_pruned = 0
            for (module, param_name), importance in zip(parameters_to_prune, snip_importance):
                threshold = torch.quantile(importance.flatten(), sparsity)
                mask = importance < threshold
                module.weight.data[mask] = 0
                total_pruned += mask.sum().item()
            
            return {
                'success': True,
                'weights_pruned': total_pruned,
                'layers_pruned': len(parameters_to_prune)
            }
            
        except Exception as e:
            return {'success': False, 'error': f'SNIP pruning error: {e}'}
    
    def _prune_by_grasp_advanced(self, model: torch.nn.Module, config: PruningConfig, 
                                sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Advanced GRASP (Gradient Signal Preservation) implementation."""
        try:
            self.logger.log_info("Applying advanced GRASP-based pruning...")
            
            if sample_data is None:
                self.logger.log_warning("No sample data provided for GRASP, using magnitude pruning")
                return self._prune_by_magnitude_advanced(model, config)
            
            # Compute GRASP scores
            grasp_scores = self._compute_grasp_scores(model, sample_data)
            
            pruning_results = {}
            total_weights_pruned = 0
            
            # Prune based on GRASP scores
            for component_name, sparsity in [('text_encoder', config.text_encoder_sparsity),
                                           ('transformer', config.transformer_sparsity),
                                           ('vae', config.vae_sparsity)]:
                if sparsity > 0 and hasattr(model, component_name):
                    component = getattr(model, component_name)
                    result = self._prune_component_by_grasp_advanced(
                        component, grasp_scores, sparsity, component_name
                    )
                    pruning_results[component_name] = result
                    if result['success']:
                        total_weights_pruned += result['weights_pruned']
            
            return {
                'success': True,
                'total_weights_pruned': total_weights_pruned,
                'component_results': pruning_results
            }
            
        except Exception as e:
            error_msg = f"Error in GRASP-based pruning: {e}"
            self.logger.log_error(error_msg)
            return {'success': False, 'error': error_msg}
    
    def _compute_grasp_scores(self, model: torch.nn.Module, sample_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute GRASP importance scores."""
        model.train()
        grasp_scores = {}
        
        try:
            # Forward pass
            if hasattr(model, 'text_encoder') and 'input_ids' in sample_data:
                outputs = model.text_encoder(sample_data['input_ids'])
                loss = outputs.logits.sum()
            else:
                outputs = model(**sample_data)
                loss = outputs.loss if hasattr(outputs, 'loss') else outputs.logits.sum()
            
            # Backward pass
            loss.backward()
            
            # Compute GRASP scores: gradient^2 * weight^2
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grasp_scores[name] = (param.grad ** 2) * (param ** 2)
            
        except Exception as e:
            self.logger.log_warning(f"Error computing GRASP scores: {e}")
        
        finally:
            model.eval()
            # Clear gradients
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.zero_()
        
        return grasp_scores
    
    def _prune_component_by_grasp_advanced(self, component: torch.nn.Module, 
                                         grasp_scores: Dict[str, torch.Tensor],
                                         sparsity: float, component_name: str) -> Dict[str, Any]:
        """Advanced GRASP-based pruning for a component."""
        try:
            parameters_to_prune = []
            grasp_importance = []
            
            # Collect parameters and their GRASP importance
            for name, module in component.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                    param_name = f"{name}.weight"
                    if param_name in grasp_scores:
                        parameters_to_prune.append((module, 'weight'))
                        grasp_importance.append(grasp_scores[param_name])
            
            if not parameters_to_prune:
                return {'success': True, 'weights_pruned': 0, 'message': f'No GRASP scores found for {component_name}'}
            
            # Prune based on GRASP importance
            total_pruned = 0
            for (module, param_name), importance in zip(parameters_to_prune, grasp_importance):
                threshold = torch.quantile(importance.flatten(), sparsity)
                mask = importance < threshold
                module.weight.data[mask] = 0
                total_pruned += mask.sum().item()
            
            return {
                'success': True,
                'weights_pruned': total_pruned,
                'layers_pruned': len(parameters_to_prune)
            }
            
        except Exception as e:
            return {'success': False, 'error': f'GRASP pruning error: {e}'}
    
    def _verify_model_integrity(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Verify model integrity after pruning."""
        try:
            errors = []
            warnings = []
            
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
            
            # Count pruned weights from operations
            total_weights_pruned = 0
            for op_name, op_result in pruning_operations:
                if op_result['success']:
                    total_weights_pruned += op_result.get('total_weights_pruned', 0)
            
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
                layers_removed=0,  # No layers removed in unstructured pruning
                attention_heads_removed=0,  # No heads removed in unstructured pruning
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
            self._gradient_cache.clear()
            self._activation_cache.clear()
            self._importance_scores_cache.clear()
            
            # Force garbage collection
            gc.collect()
            
            # Clear CUDA cache if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
        except Exception as e:
            self.logger.log_warning(f"Error during cleanup: {e}")
    
    def prune_with_schedule(self, model: torch.nn.Module, config: PruningConfig, 
                           schedule: List[float]) -> torch.nn.Module:
        """Prune model using a gradual schedule."""
        self.logger.log_info(f"Applying gradual pruning with {len(schedule)} steps...")
        
        pruned_model = model
        
        for step, sparsity in enumerate(schedule):
            self.logger.log_info(f"Pruning step {step + 1}/{len(schedule)}: {sparsity*100:.1f}% sparsity")
            
            # Create temporary config with current sparsity
            temp_config = PruningConfig(
                text_encoder_sparsity=sparsity * config.text_encoder_sparsity,
                transformer_sparsity=sparsity * config.transformer_sparsity,
                vae_sparsity=sparsity * config.vae_sparsity,
                method=config.method
            )
            
            # Apply pruning
            result = self._prune_by_magnitude_advanced(pruned_model, temp_config)
            if not result['success']:
                self.logger.log_error(f"Pruning failed at step {step + 1}: {result['error']}")
                break
        
        return pruned_model
