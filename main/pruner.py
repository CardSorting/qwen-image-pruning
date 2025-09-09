"""
Main pruner orchestrator for Qwen-Image models.
Coordinates different pruning strategies and provides a unified interface.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Union
import os
import json
from datetime import datetime
from ..core.types import PruningConfig, PruningResult, ModelAnalysis, PruningStrategy
from ..core.interfaces import ILogger
from ..analyzers.model_analyzer import ModelAnalyzer
from ..pruners.structured_pruner import StructuredPruner
from ..pruners.unstructured_pruner import UnstructuredPruner
from ..config.config_manager import ConfigManager
from ..config.presets import create_pruning_presets

# Import new modular utilities
from ..evaluation.quality_evaluator import QualityEvaluator
from ..metrics.parameter_counter import ParameterCounter
from ..metrics.memory_estimator import MemoryEstimator
from ..model_utils.model_loader import ModelLoader
from ..progressive.progressive_step_manager import ProgressiveStepManager
from ..hybrid.hybrid_coordinator import HybridPruningCoordinator


class QwenModelPruner:
    """Main orchestrator for Qwen-Image model pruning."""
    
    def __init__(self, model_path: str, logger: Optional[ILogger] = None):
        self.model_path = model_path
        self.logger = logger or self._create_default_logger()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize core components
        self.analyzer = ModelAnalyzer(logger)
        self.structured_pruner = StructuredPruner(logger)
        self.unstructured_pruner = UnstructuredPruner(logger)
        self.config_manager = ConfigManager(logger=logger)
        
        # Initialize new modular utilities
        self.quality_evaluator = QualityEvaluator(logger)
        self.parameter_counter = ParameterCounter(logger)
        self.memory_estimator = MemoryEstimator(logger)
        self.model_loader = ModelLoader(logger)
        self.progressive_manager = ProgressiveStepManager(logger)
        self.hybrid_coordinator = HybridPruningCoordinator(logger)
        
        # Configure hybrid coordinator
        self.hybrid_coordinator.set_pruners(self.structured_pruner, self.unstructured_pruner)
        
        # Cache for analysis results
        self.analysis_cache = None
        self.pruning_history = []
        self.original_model_metrics = None
    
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
    
    def analyze_model(self, force_reanalysis: bool = False) -> ModelAnalysis:
        """Analyze the model structure and importance metrics."""
        if self.analysis_cache is None or force_reanalysis:
            self.logger.log_info("Analyzing model structure...")
            
            # Load model for analysis
            model = self._load_model()
            self.analysis_cache = self.analyzer.analyze(model)
            
            self.logger.log_info("Model analysis completed")
        
        return self.analysis_cache
    
    def prune_model(self, config: PruningConfig, output_path: Optional[str] = None) -> PruningResult:
        """Prune the model according to the given configuration."""
        self.logger.log_info("Starting model pruning...")
        
        try:
            # Load the model
            model = self._load_model()
            
            # Analyze model if not cached
            if self.analysis_cache is None:
                self.analysis_cache = self.analyzer.analyze(model)
            
            # Apply pruning based on strategy
            if config.strategy == PruningStrategy.STRUCTURED:
                result = self.structured_pruner.prune(model, config)
            elif config.strategy == PruningStrategy.UNSTRUCTURED:
                result = self.unstructured_pruner.prune(model, config)
            elif config.strategy == PruningStrategy.HYBRID:
                result = self._apply_hybrid_pruning(model, config)
            elif config.strategy == PruningStrategy.PROGRESSIVE:
                result = self._apply_progressive_pruning(model, config)
            else:
                raise ValueError(f"Unknown pruning strategy: {config.strategy}")
            
            # Save pruned model if output path provided
            if output_path and result.success:
                self._save_pruned_model(result.pruned_model, output_path, config)
            
            # Record pruning operation with proper timestamp
            self.pruning_history.append({
                'config': config.to_dict(),
                'result': result.to_dict(),
                'timestamp': datetime.now().isoformat(),
                'duration_seconds': 0.0,  # Would need actual timing
                'strategy': config.strategy.value,
                'success': result.success
            })
            
            self.logger.log_info("Model pruning completed successfully")
            return result
            
        except Exception as e:
            error_msg = f"Error during model pruning: {e}"
            self.logger.log_error(error_msg)
            return PruningResult(
                success=False,
                error_message=error_msg
            )
    
    def _apply_hybrid_pruning(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Apply hybrid pruning using the hybrid coordinator."""
        self.logger.log_info("Applying hybrid pruning strategy using coordinator...")
        
        return self.hybrid_coordinator.coordinate_hybrid_pruning(model, config)
    
    def _apply_progressive_pruning(self, model: torch.nn.Module, config: PruningConfig) -> PruningResult:
        """Apply progressive pruning using the progressive step manager."""
        self.logger.log_info("Applying progressive pruning strategy using step manager...")
        
        # Start progressive pruning session
        self.progressive_manager.start_progressive_pruning(config.progressive_steps, config)
        
        current_model = model
        best_model = model
        best_quality = 1.0
        
        for step in range(config.progressive_steps):
            self.logger.log_info(f"Progressive step {step + 1}/{config.progressive_steps}")
            
            # Calculate pruning amount for this step
            step_ratio = (step + 1) / config.progressive_steps
            
            # Create step-specific config
            step_config = self._create_progressive_step_config(config, step_ratio)
            
            # Execute step using the progressive manager
            def pruner_func(model, config):
                if config.strategy == PruningStrategy.STRUCTURED:
                    return self.structured_pruner.prune(model, config)
                else:
                    return self.unstructured_pruner.prune(model, config)
            
            result, step_metrics = self.progressive_manager.execute_step(
                step + 1, current_model, step_config, pruner_func
            )
            
            if not result.success:
                self.logger.log_warning(f"Pruning failed at step {step + 1}, using previous model")
                break
            
            current_model = result.pruned_model
            
            # Evaluate quality if needed
            if (step + 1) % config.evaluation_interval == 0:
                quality_score = self._evaluate_model_quality(current_model)
                
                # Check if we should continue
                should_continue, reason = self.progressive_manager.should_continue_pruning(
                    step + 1, quality_score, config.max_quality_loss
                )
                
                if not should_continue:
                    self.logger.log_info(f"Stopping progressive pruning: {reason}")
                    break
                
                if quality_score > best_quality:
                    best_model = current_model
                    best_quality = quality_score
        
        # Finish progressive pruning session
        final_summary = self.progressive_manager.finish_progressive_pruning(best_model)
        
        # Compute final metrics
        final_metrics = self._combine_pruning_metrics(best_model, config)
        
        return PruningResult(
            success=True,
            pruned_model=best_model,
            metrics=final_metrics
        )
    
    def _create_progressive_step_config(self, base_config: PruningConfig, step_ratio: float) -> PruningConfig:
        """Create configuration for a progressive pruning step."""
        # Scale down the pruning amounts
        step_config = PruningConfig(
            strategy=base_config.strategy,
            method=base_config.method,
            text_encoder_layers_to_remove=base_config.text_encoder_layers_to_remove[:int(len(base_config.text_encoder_layers_to_remove) * step_ratio)],
            transformer_layers_to_remove=base_config.transformer_layers_to_remove[:int(len(base_config.transformer_layers_to_remove) * step_ratio)],
            attention_heads_to_remove={k: v[:int(len(v) * step_ratio)] for k, v in base_config.attention_heads_to_remove.items()},
            text_encoder_sparsity=base_config.text_encoder_sparsity * step_ratio,
            transformer_sparsity=base_config.transformer_sparsity * step_ratio,
            vae_sparsity=base_config.vae_sparsity * step_ratio,
            target_memory_gb=base_config.target_memory_gb,
            max_quality_loss=base_config.max_quality_loss
        )
        
        return step_config
    
    def _evaluate_model_quality(self, model: torch.nn.Module) -> float:
        """Evaluate model quality using real implementation."""
        return self.quality_evaluator.evaluate_model_quality(model, num_samples=3)
    
    def _combine_pruning_metrics(self, model: torch.nn.Module, config: PruningConfig) -> Any:
        """Combine metrics from different pruning operations using real implementations."""
        from ..core.types import PruningMetrics
        
        # Get current model metrics
        current_params = sum(p.numel() for p in model.parameters())
        current_memory = self.memory_estimator.estimate_model_memory(model)
        
        # Get original metrics if available
        if self.original_model_metrics is None:
            # If no original metrics, use current as baseline
            original_params = current_params
            original_memory = current_memory.get('total', 0.0)
        else:
            original_params = self.original_model_metrics.get('total_parameters', current_params)
            original_memory = self.original_model_metrics.get('memory_gb', current_memory.get('total', 0.0))
        
        # Calculate reductions
        parameter_reduction = (original_params - current_params) / original_params if original_params > 0 else 0.0
        memory_reduction = (original_memory - current_memory.get('total', 0.0)) / original_memory if original_memory > 0 else 0.0
        
        # Evaluate quality
        quality_score = self.quality_evaluator.evaluate_model_quality(model, num_samples=2)
        
        return PruningMetrics(
            original_parameters=original_params,
            pruned_parameters=current_params,
            parameter_reduction=parameter_reduction,
            original_memory_gb=original_memory,
            pruned_memory_gb=current_memory.get('total', 0.0),
            memory_reduction=memory_reduction,
            inference_time_seconds=0.0,  # Would need actual measurement
            memory_peak_gb=current_memory.get('total', 0.0),
            quality_score=quality_score,
            layers_removed=len(config.text_encoder_layers_to_remove) + len(config.transformer_layers_to_remove),
            attention_heads_removed=sum(len(heads) for heads in config.attention_heads_to_remove.values()),
            sparsity_applied=(config.text_encoder_sparsity + config.transformer_sparsity + config.vae_sparsity) / 3
        )
    
    def _load_model(self) -> torch.nn.Module:
        """Load the model from the specified path using robust model loader."""
        try:
            model = self.model_loader.load_model(
                self.model_path,
                torch_dtype=torch.float16,
                local_files_only=True,
                use_safetensors=True
            )
            
            # Validate the loaded model
            validation_result = self.model_loader.validate_model(model)
            if not validation_result['is_valid']:
                self.logger.log_warning(f"Model validation warnings: {validation_result['warnings']}")
                if validation_result['errors']:
                    raise RuntimeError(f"Model validation errors: {validation_result['errors']}")
            
            # Store original model metrics for comparison
            if self.original_model_metrics is None:
                param_counts = self.parameter_counter.count_parameters(model)
                memory_estimate = self.memory_estimator.estimate_model_memory(model)
                self.original_model_metrics = {
                    'total_parameters': param_counts['total'],
                    'memory_gb': memory_estimate['total'],
                    'component_parameters': param_counts
                }
            
            return model
            
        except Exception as e:
            self.logger.log_error(f"Error loading model: {e}")
            raise
    
    def _save_pruned_model(self, model: torch.nn.Module, output_path: str, config: PruningConfig):
        """Save the pruned model to the specified path."""
        self.logger.log_info(f"Saving pruned model to {output_path}")
        
        try:
            os.makedirs(output_path, exist_ok=True)
            
            # Save the model
            if hasattr(model, 'save_pretrained'):
                model.save_pretrained(output_path)
            else:
                torch.save(model.state_dict(), os.path.join(output_path, "model.pt"))
            
            # Save pruning configuration
            config_path = os.path.join(output_path, "pruning_config.json")
            with open(config_path, 'w') as f:
                json.dump(config.to_dict(), f, indent=2)
            
            # Save pruning metadata
            metadata = {
                'pruning_applied': True,
                'timestamp': datetime.now().isoformat(),
                'model_path': self.model_path,
                'pruning_history': self.pruning_history,
                'original_model_metrics': self.original_model_metrics
            }
            
            metadata_path = os.path.join(output_path, "pruning_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            self.logger.log_info("Pruned model saved successfully")
            
        except Exception as e:
            self.logger.log_error(f"Error saving pruned model: {e}")
            raise
    
    def get_preset_config(self, preset_name: str) -> PruningConfig:
        """Get a preset configuration."""
        presets = create_pruning_presets()
        if preset_name in presets:
            return presets[preset_name]
        else:
            raise ValueError(f"Unknown preset: {preset_name}. Available presets: {list(presets.keys())}")
    
    def recommend_pruning_strategy(self, target_memory_gb: float) -> PruningConfig:
        """Recommend pruning strategy based on target memory."""
        if self.analysis_cache is None:
            self.analyze_model()
        
        current_memory = self.analysis_cache.memory_usage.get('total', 20.0)
        return self.config_manager.optimize_config_for_target(target_memory_gb, current_memory)
    
    def get_pruning_history(self) -> List[Dict[str, Any]]:
        """Get history of pruning operations."""
        return self.pruning_history.copy()
    
    def clear_pruning_history(self):
        """Clear pruning history."""
        self.pruning_history.clear()
    
    def print_pruning_statistics(self, result: PruningResult):
        """Print statistics about the pruning operation."""
        if not result.success:
            self.logger.log_error(f"Pruning failed: {result.error_message}")
            return
        
        metrics = result.metrics
        if metrics is None:
            return
        
        self.logger.log_info("=" * 50)
        self.logger.log_info("PRUNING STATISTICS")
        self.logger.log_info("=" * 50)
        
        self.logger.log_info(f"Parameters:")
        self.logger.log_info(f"  Original: {metrics.original_parameters:,} ({metrics.original_parameters/1e9:.2f}B)")
        self.logger.log_info(f"  Pruned: {metrics.pruned_parameters:,} ({metrics.pruned_parameters/1e9:.2f}B)")
        self.logger.log_info(f"  Reduction: {metrics.parameter_reduction*100:.1f}%")
        
        self.logger.log_info(f"Memory Usage (float16):")
        self.logger.log_info(f"  Original: {metrics.original_memory_gb:.2f} GB")
        self.logger.log_info(f"  Pruned: {metrics.pruned_memory_gb:.2f} GB")
        self.logger.log_info(f"  Reduction: {metrics.memory_reduction*100:.1f}%")
        
        self.logger.log_info(f"Components Removed:")
        self.logger.log_info(f"  Layers: {metrics.layers_removed}")
        self.logger.log_info(f"  Attention Heads: {metrics.attention_heads_removed}")
        self.logger.log_info(f"  Average Sparsity: {metrics.sparsity_applied*100:.1f}%")
        
        self.logger.log_info("=" * 50)
