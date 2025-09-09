"""
Memory Analyzer

Specialized module for memory usage analysis including parameter counting,
memory estimation for different precision levels, and memory optimization insights.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from ...core.interfaces import ILogger


class MemoryAnalyzer:
    """Analyzes memory usage and provides memory optimization insights."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._get_default_logger()
        self._cache = {}
    
    def estimate_memory_usage(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Estimate advanced memory usage with detailed breakdown."""
        memory_analysis = {
            'total_parameters': 0,
            'component_parameters': {},
            'memory_usage': {},
            'memory_breakdown': {},
            'optimization_suggestions': []
        }
        
        try:
            # Count total parameters
            total_params = sum(p.numel() for p in model.parameters())
            memory_analysis['total_parameters'] = total_params
            
            # Count parameters by component
            component_params = self._count_component_parameters(model)
            memory_analysis['component_parameters'] = component_params
            
            # Estimate memory usage for different precision levels
            memory_usage = self._estimate_precision_memory_usage(component_params)
            memory_analysis['memory_usage'] = memory_usage
            
            # Provide detailed memory breakdown
            memory_breakdown = self._compute_memory_breakdown(model)
            memory_analysis['memory_breakdown'] = memory_breakdown
            
            # Generate optimization suggestions
            optimization_suggestions = self._generate_optimization_suggestions(memory_usage, total_params)
            memory_analysis['optimization_suggestions'] = optimization_suggestions
            
        except Exception as e:
            self.logger.log_warning(f"Error estimating memory usage: {e}")
        
        return memory_analysis
    
    def _count_component_parameters(self, model: torch.nn.Module) -> Dict[str, int]:
        """Count parameters by model component."""
        component_params = {
            'text_encoder': 0,
            'transformer': 0,
            'vae': 0,
            'other': 0
        }
        
        try:
            # Count text encoder parameters
            if hasattr(model, 'text_encoder'):
                component_params['text_encoder'] = sum(p.numel() for p in model.text_encoder.parameters())
            
            # Count transformer parameters
            if hasattr(model, 'transformer'):
                component_params['transformer'] = sum(p.numel() for p in model.transformer.parameters())
            
            # Count VAE parameters
            if hasattr(model, 'vae'):
                component_params['vae'] = sum(p.numel() for p in model.vae.parameters())
            
            # Count other parameters
            total_counted = sum(component_params.values())
            total_actual = sum(p.numel() for p in model.parameters())
            component_params['other'] = total_actual - total_counted
            
        except Exception as e:
            self.logger.log_warning(f"Error counting component parameters: {e}")
        
        return component_params
    
    def _estimate_precision_memory_usage(self, component_params: Dict[str, int]) -> Dict[str, Dict[str, float]]:
        """Estimate memory usage for different precision levels."""
        memory_usage = {}
        
        try:
            for component, params in component_params.items():
                memory_usage[component] = {
                    'float32': params * 4 / (1024**3),  # 4 bytes per float32 parameter
                    'float16': params * 2 / (1024**3),  # 2 bytes per float16 parameter
                    'int8': params * 1 / (1024**3),     # 1 byte per int8 parameter
                    'int4': params * 0.5 / (1024**3),   # 0.5 bytes per int4 parameter
                }
            
            # Add total memory usage
            total_params = sum(component_params.values())
            memory_usage['total'] = {
                'float32': total_params * 4 / (1024**3),
                'float16': total_params * 2 / (1024**3),
                'int8': total_params * 1 / (1024**3),
                'int4': total_params * 0.5 / (1024**3),
            }
            
        except Exception as e:
            self.logger.log_warning(f"Error estimating precision memory usage: {e}")
        
        return memory_usage
    
    def _compute_memory_breakdown(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Compute detailed memory breakdown."""
        breakdown = {
            'layer_wise_parameters': {},
            'parameter_distribution': {},
            'memory_efficiency': {}
        }
        
        try:
            # Layer-wise parameter counting
            layer_params = {}
            for name, module in model.named_modules():
                if len(list(module.children())) == 0:  # Leaf modules only
                    param_count = sum(p.numel() for p in module.parameters())
                    if param_count > 0:
                        layer_params[name] = param_count
            
            breakdown['layer_wise_parameters'] = layer_params
            
            # Parameter distribution analysis
            all_params = [p.numel() for p in model.parameters()]
            if all_params:
                breakdown['parameter_distribution'] = {
                    'mean': np.mean(all_params),
                    'std': np.std(all_params),
                    'min': np.min(all_params),
                    'max': np.max(all_params),
                    'median': np.median(all_params)
                }
            
            # Memory efficiency analysis
            total_params = sum(all_params)
            breakdown['memory_efficiency'] = {
                'total_parameters': total_params,
                'unique_parameters': len(set(all_params)),
                'parameter_reuse_ratio': len(all_params) / len(set(all_params)) if all_params else 0
            }
            
        except Exception as e:
            self.logger.log_warning(f"Error computing memory breakdown: {e}")
        
        return breakdown
    
    def _generate_optimization_suggestions(self, memory_usage: Dict[str, Dict[str, float]], total_params: int) -> List[str]:
        """Generate memory optimization suggestions."""
        suggestions = []
        
        try:
            # Check if model is large
            if total_params > 1e9:  # > 1B parameters
                suggestions.append("Model is very large (>1B parameters). Consider aggressive pruning.")
            
            # Check memory usage for different precisions
            if 'total' in memory_usage:
                total_memory = memory_usage['total']
                
                if total_memory['float32'] > 20:  # > 20GB
                    suggestions.append("Float32 memory usage is very high. Consider using float16 or int8 quantization.")
                
                if total_memory['float16'] > 10:  # > 10GB
                    suggestions.append("Float16 memory usage is high. Consider int8 quantization or pruning.")
                
                if total_memory['int8'] > 5:  # > 5GB
                    suggestions.append("Int8 memory usage is moderate. Consider int4 quantization or aggressive pruning.")
            
            # Component-specific suggestions
            for component, usage in memory_usage.items():
                if component == 'total':
                    continue
                
                if usage['float32'] > 5:  # > 5GB
                    suggestions.append(f"{component} component is memory-intensive. Consider component-specific optimization.")
            
            # General suggestions
            suggestions.extend([
                "Consider using gradient checkpointing to reduce memory during training.",
                "Use CPU offloading for less frequently accessed components.",
                "Implement dynamic batching to optimize memory usage.",
                "Consider using XFormers for memory-efficient attention computation."
            ])
            
        except Exception as e:
            self.logger.log_warning(f"Error generating optimization suggestions: {e}")
        
        return suggestions
    
    def analyze_memory_bottlenecks(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Analyze potential memory bottlenecks."""
        bottlenecks = {
            'large_layers': [],
            'memory_heavy_components': [],
            'optimization_opportunities': []
        }
        
        try:
            # Find large layers
            for name, module in model.named_modules():
                if len(list(module.children())) == 0:  # Leaf modules only
                    param_count = sum(p.numel() for p in module.parameters())
                    if param_count > 1e6:  # > 1M parameters
                        bottlenecks['large_layers'].append({
                            'name': name,
                            'parameters': param_count,
                            'type': type(module).__name__
                        })
            
            # Find memory-heavy components
            component_params = self._count_component_parameters(model)
            for component, params in component_params.items():
                if params > 1e8:  # > 100M parameters
                    bottlenecks['memory_heavy_components'].append({
                        'component': component,
                        'parameters': params
                    })
            
            # Identify optimization opportunities
            if bottlenecks['large_layers']:
                bottlenecks['optimization_opportunities'].append("Large layers detected. Consider layer-wise pruning.")
            
            if bottlenecks['memory_heavy_components']:
                bottlenecks['optimization_opportunities'].append("Memory-heavy components detected. Consider component-specific optimization.")
            
        except Exception as e:
            self.logger.log_warning(f"Error analyzing memory bottlenecks: {e}")
        
        return bottlenecks
    
    def estimate_pruning_memory_savings(self, model: torch.nn.Module, pruning_config: Dict[str, Any]) -> Dict[str, float]:
        """Estimate memory savings from pruning with advanced memory constraint analysis."""
        savings = {
            'parameter_reduction': 0.0,
            'memory_reduction_float32': 0.0,
            'memory_reduction_float16': 0.0,
            'memory_reduction_int8': 0.0,
            'memory_reduction_int4': 0.0,
            'inference_memory_savings': 0.0,
            'training_memory_savings': 0.0,
            'activation_memory_savings': 0.0
        }
        
        try:
            # Estimate parameter reduction based on pruning config
            total_params = sum(p.numel() for p in model.parameters())
            
            # Calculate reduction based on sparsity and layer removal
            text_encoder_config = pruning_config.get('text_encoder', {})
            transformer_config = pruning_config.get('transformer', {})
            vae_config = pruning_config.get('vae', {})
            
            text_encoder_sparsity = text_encoder_config.get('sparsity', 0.0)
            transformer_sparsity = transformer_config.get('sparsity', 0.0)
            vae_sparsity = vae_config.get('sparsity', 0.0)
            
            # Estimate component-wise reduction including layer removal
            component_params = self._count_component_parameters(model)
            
            # Text encoder reduction (sparsity + layer removal)
            text_encoder_reduction = component_params['text_encoder'] * text_encoder_sparsity
            layers_to_remove = text_encoder_config.get('layers_to_remove', [])
            if layers_to_remove:
                # Estimate parameters per layer
                if hasattr(model, 'text_encoder') and hasattr(model.text_encoder, 'model'):
                    if hasattr(model.text_encoder.model, 'layers'):
                        layers = model.text_encoder.model.layers
                        params_per_layer = sum(p.numel() for p in layers[0].parameters()) if layers else 0
                        text_encoder_reduction += len(layers_to_remove) * params_per_layer
            
            # Transformer reduction (sparsity + layer removal)
            transformer_reduction = component_params['transformer'] * transformer_sparsity
            transformer_layers_to_remove = transformer_config.get('layers_to_remove', [])
            if transformer_layers_to_remove:
                # Estimate parameters per transformer block
                if hasattr(model, 'transformer') and hasattr(model.transformer, 'transformer_blocks'):
                    blocks = model.transformer.transformer_blocks
                    params_per_block = sum(p.numel() for p in blocks[0].parameters()) if blocks else 0
                    transformer_reduction += len(transformer_layers_to_remove) * params_per_block
            
            # VAE reduction (sparsity only, no layer removal for VAE)
            vae_reduction = component_params['vae'] * vae_sparsity
            
            total_reduction = text_encoder_reduction + transformer_reduction + vae_reduction
            savings['parameter_reduction'] = total_reduction
            
            # Calculate memory savings for different precisions
            savings['memory_reduction_float32'] = total_reduction * 4 / (1024**3)
            savings['memory_reduction_float16'] = total_reduction * 2 / (1024**3)
            savings['memory_reduction_int8'] = total_reduction * 1 / (1024**3)
            savings['memory_reduction_int4'] = total_reduction * 0.5 / (1024**3)
            
            # Estimate inference memory savings (parameters + activations)
            inference_savings = savings['memory_reduction_float16']  # Use float16 as baseline
            # Add activation memory savings (rough estimate: 20% of parameter memory)
            activation_savings = inference_savings * 0.2
            savings['activation_memory_savings'] = activation_savings
            savings['inference_memory_savings'] = inference_savings + activation_savings
            
            # Estimate training memory savings (parameters + gradients + activations)
            training_savings = savings['memory_reduction_float16'] * 3  # Parameters + gradients + activations
            savings['training_memory_savings'] = training_savings
            
        except Exception as e:
            self.logger.log_warning(f"Error estimating pruning memory savings: {e}")
        
        return savings
    
    def monitor_memory_usage(self, model: torch.nn.Module, sample_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """Monitor real-time memory usage during model execution."""
        memory_stats = {
            'peak_memory_allocated': 0.0,
            'peak_memory_reserved': 0.0,
            'current_memory_allocated': 0.0,
            'current_memory_reserved': 0.0,
            'memory_fragmentation': 0.0,
            'gpu_utilization': 0.0
        }
        
        try:
            if torch.cuda.is_available():
                # Clear CUDA cache before measurement
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                
                # Get initial memory state
                initial_allocated = torch.cuda.memory_allocated() / (1024**3)
                initial_reserved = torch.cuda.memory_reserved() / (1024**3)
                
                # Move model to GPU if not already there
                device = next(model.parameters()).device
                if device.type != 'cuda':
                    model = model.cuda()
                
                # Forward pass with sample data
                with torch.no_grad():
                    if sample_data is not None:
                        if 'input_ids' in sample_data:
                            input_ids = sample_data['input_ids'].cuda()
                            _ = model(input_ids)
                        elif 'hidden_states' in sample_data:
                            hidden_states = sample_data['hidden_states'].cuda()
                            _ = model(hidden_states)
                        else:
                            dummy_input = torch.randn(1, 512, device='cuda')
                            _ = model(dummy_input)
                    else:
                        dummy_input = torch.randn(1, 512, device='cuda')
                        _ = model(dummy_input)
                
                # Get peak memory usage
                peak_allocated = torch.cuda.max_memory_allocated() / (1024**3)
                peak_reserved = torch.cuda.max_memory_reserved() / (1024**3)
                
                # Get current memory usage
                current_allocated = torch.cuda.memory_allocated() / (1024**3)
                current_reserved = torch.cuda.memory_reserved() / (1024**3)
                
                # Calculate memory fragmentation
                fragmentation = (current_reserved - current_allocated) / current_reserved if current_reserved > 0 else 0.0
                
                memory_stats.update({
                    'peak_memory_allocated': peak_allocated,
                    'peak_memory_reserved': peak_reserved,
                    'current_memory_allocated': current_allocated,
                    'current_memory_reserved': current_reserved,
                    'memory_fragmentation': fragmentation,
                    'gpu_utilization': (current_allocated / peak_reserved) if peak_reserved > 0 else 0.0
                })
                
                # Clean up
                torch.cuda.empty_cache()
            else:
                # CPU memory monitoring (simplified)
                import psutil
                process = psutil.Process()
                memory_info = process.memory_info()
                memory_stats.update({
                    'current_memory_allocated': memory_info.rss / (1024**3),
                    'current_memory_reserved': memory_info.vms / (1024**3)
                })
                
        except Exception as e:
            self.logger.log_warning(f"Error monitoring memory usage: {e}")
        
        return memory_stats
    
    def optimize_memory_constraints(self, model: torch.nn.Module, target_memory_gb: float) -> Dict[str, Any]:
        """Optimize model for specific memory constraints."""
        optimization_plan = {
            'target_memory_gb': target_memory_gb,
            'current_memory_gb': 0.0,
            'memory_reduction_needed': 0.0,
            'optimization_strategies': [],
            'recommended_precision': 'float32',
            'recommended_sparsity': {},
            'recommended_layers_to_remove': {}
        }
        
        try:
            # Get current memory usage
            memory_usage = self.estimate_memory_usage(model)
            current_memory = memory_usage['memory_usage']['total']['float32']
            optimization_plan['current_memory_gb'] = current_memory
            
            # Calculate memory reduction needed
            memory_reduction_needed = current_memory - target_memory_gb
            optimization_plan['memory_reduction_needed'] = memory_reduction_needed
            
            if memory_reduction_needed <= 0:
                optimization_plan['optimization_strategies'].append("Model already fits within memory constraints")
                return optimization_plan
            
            # Determine optimization strategies based on memory reduction needed
            if memory_reduction_needed > current_memory * 0.5:
                # Aggressive optimization needed
                optimization_plan['recommended_precision'] = 'int8'
                optimization_plan['recommended_sparsity'] = {
                    'text_encoder': 0.3,
                    'transformer': 0.4,
                    'vae': 0.1
                }
                optimization_plan['optimization_strategies'].extend([
                    "Use int8 quantization for maximum memory savings",
                    "Apply aggressive pruning (30-40% sparsity)",
                    "Remove least important layers",
                    "Use gradient checkpointing",
                    "Implement CPU offloading for less critical components"
                ])
            elif memory_reduction_needed > current_memory * 0.25:
                # Moderate optimization needed
                optimization_plan['recommended_precision'] = 'float16'
                optimization_plan['recommended_sparsity'] = {
                    'text_encoder': 0.15,
                    'transformer': 0.2,
                    'vae': 0.05
                }
                optimization_plan['optimization_strategies'].extend([
                    "Use float16 precision",
                    "Apply moderate pruning (15-20% sparsity)",
                    "Remove least important layers",
                    "Use gradient checkpointing"
                ])
            else:
                # Light optimization needed
                optimization_plan['recommended_precision'] = 'float16'
                optimization_plan['recommended_sparsity'] = {
                    'text_encoder': 0.1,
                    'transformer': 0.1,
                    'vae': 0.05
                }
                optimization_plan['optimization_strategies'].extend([
                    "Use float16 precision",
                    "Apply light pruning (10% sparsity)",
                    "Use gradient checkpointing"
                ])
            
            # Estimate memory savings from recommended optimizations
            component_params = self._count_component_parameters(model)
            total_params = sum(component_params.values())
            
            # Calculate parameter reduction from sparsity
            sparsity_reduction = 0.0
            for component, sparsity in optimization_plan['recommended_sparsity'].items():
                sparsity_reduction += component_params[component] * sparsity
            
            # Calculate memory savings
            if optimization_plan['recommended_precision'] == 'int8':
                memory_savings = (total_params - sparsity_reduction) * 1 / (1024**3)  # 1 byte per int8 param
            elif optimization_plan['recommended_precision'] == 'float16':
                memory_savings = (total_params - sparsity_reduction) * 2 / (1024**3)  # 2 bytes per float16 param
            else:
                memory_savings = (total_params - sparsity_reduction) * 4 / (1024**3)  # 4 bytes per float32 param
            
            optimization_plan['estimated_memory_after_optimization'] = current_memory - memory_savings
            
        except Exception as e:
            self.logger.log_warning(f"Error optimizing memory constraints: {e}")
        
        return optimization_plan
    
    def clear_cache(self):
        """Clear memory analysis cache."""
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
