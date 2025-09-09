"""
Configuration manager for Qwen-Image pruning system.
Handles loading, saving, and managing pruning configurations.
"""

import json
import os
import time
from typing import Dict, List, Optional, Any
from ..core.types import PruningConfig, PruningStrategy, PruningMethod
from ..core.interfaces import IConfigManager, ILogger


class ConfigManager(IConfigManager):
    """Manages pruning configurations with persistence."""
    
    def __init__(self, config_file: str = "pruning_configs.json", logger: Optional[ILogger] = None):
        self.config_file = config_file
        self.logger = logger or self._create_default_logger()
        self.configs = self._load_configs()
    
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
    
    def get_config(self, name: str) -> Optional[PruningConfig]:
        """Get a configuration by name."""
        if name in self.configs:
            config_data = self.configs[name]['config']
            return PruningConfig.from_dict(config_data)
        else:
            self.logger.log_warning(f"Configuration '{name}' not found")
            return None
    
    def save_config(self, name: str, config: PruningConfig) -> bool:
        """Save a configuration with the given name."""
        try:
            self.configs[name] = {
                'config': config.to_dict(),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'description': getattr(config, 'description', '')
            }
            
            self._save_configs()
            self.logger.log_info(f"Configuration '{name}' saved successfully")
            return True
            
        except Exception as e:
            self.logger.log_error(f"Error saving configuration '{name}': {e}")
            return False
    
    def list_configs(self) -> List[str]:
        """List all available configuration names."""
        return list(self.configs.keys())
    
    def delete_config(self, name: str) -> bool:
        """Delete a configuration by name."""
        if name in self.configs:
            del self.configs[name]
            self._save_configs()
            self.logger.log_info(f"Configuration '{name}' deleted successfully")
            return True
        else:
            self.logger.log_warning(f"Configuration '{name}' not found for deletion")
            return False
    
    def _load_configs(self) -> Dict[str, Any]:
        """Load configurations from file."""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.log_error(f"Error loading configurations: {e}")
                return {}
        return {}
    
    def _save_configs(self):
        """Save configurations to file."""
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.configs, f, indent=2)
        except Exception as e:
            self.logger.log_error(f"Error saving configurations: {e}")
    
    def optimize_config_for_target(self, target_memory_gb: float, current_memory_gb: float) -> PruningConfig:
        """Optimize configuration for target memory."""
        reduction_factor = target_memory_gb / current_memory_gb
        
        if reduction_factor > 0.8:
            # Conservative pruning
            return PruningConfig(
                strategy=PruningStrategy.HYBRID,
                method=PruningMethod.MAGNITUDE,
                text_encoder_sparsity=0.05,
                transformer_sparsity=0.1,
                vae_sparsity=0.02,
                target_memory_gb=target_memory_gb,
                max_quality_loss=0.05,
                preserve_important_heads=True,
                preserve_important_layers=True
            )
        elif reduction_factor > 0.5:
            # Moderate pruning
            return PruningConfig(
                strategy=PruningStrategy.HYBRID,
                method=PruningMethod.MAGNITUDE,
                text_encoder_sparsity=0.2,
                transformer_sparsity=0.3,
                vae_sparsity=0.1,
                target_memory_gb=target_memory_gb,
                max_quality_loss=0.1,
                preserve_important_heads=True,
                preserve_important_layers=True
            )
        elif reduction_factor > 0.3:
            # Aggressive pruning
            return PruningConfig(
                strategy=PruningStrategy.HYBRID,
                method=PruningMethod.MAGNITUDE,
                text_encoder_sparsity=0.4,
                transformer_sparsity=0.5,
                vae_sparsity=0.2,
                target_memory_gb=target_memory_gb,
                max_quality_loss=0.15,
                preserve_important_heads=False,
                preserve_important_layers=False
            )
        else:
            # Extreme pruning
            return PruningConfig(
                strategy=PruningStrategy.HYBRID,
                method=PruningMethod.MAGNITUDE,
                text_encoder_sparsity=0.6,
                transformer_sparsity=0.7,
                vae_sparsity=0.3,
                target_memory_gb=target_memory_gb,
                max_quality_loss=0.25,
                preserve_important_heads=False,
                preserve_important_layers=False
            )
    
    def suggest_pruning_strategy(self, model_analysis: Dict[str, Any]) -> PruningConfig:
        """Suggest pruning strategy based on model analysis."""
        # Analyze model structure to suggest appropriate pruning
        total_params = model_analysis.get('total_parameters', 0)
        memory_usage = model_analysis.get('memory_usage', {})
        total_memory = memory_usage.get('total', 0)
        
        # Determine strategy based on model size
        if total_memory > 20:  # Very large model
            return PruningConfig(
                strategy=PruningStrategy.HYBRID,
                method=PruningMethod.MAGNITUDE,
                text_encoder_sparsity=0.3,
                transformer_sparsity=0.4,
                vae_sparsity=0.1,
                target_memory_gb=8.0,
                max_quality_loss=0.15
            )
        elif total_memory > 10:  # Large model
            return PruningConfig(
                strategy=PruningStrategy.HYBRID,
                method=PruningMethod.MAGNITUDE,
                text_encoder_sparsity=0.2,
                transformer_sparsity=0.3,
                vae_sparsity=0.05,
                target_memory_gb=5.0,
                max_quality_loss=0.1
            )
        else:  # Medium model
            return PruningConfig(
                strategy=PruningStrategy.UNSTRUCTURED,
                method=PruningMethod.MAGNITUDE,
                text_encoder_sparsity=0.1,
                transformer_sparsity=0.15,
                vae_sparsity=0.02,
                target_memory_gb=3.0,
                max_quality_loss=0.05
            )
    
    def validate_config(self, config: PruningConfig) -> List[str]:
        """Validate a pruning configuration and return warnings."""
        warnings = []
        
        # Check sparsity values
        if config.text_encoder_sparsity < 0 or config.text_encoder_sparsity > 1:
            warnings.append("Text encoder sparsity should be between 0 and 1")
        
        if config.transformer_sparsity < 0 or config.transformer_sparsity > 1:
            warnings.append("Transformer sparsity should be between 0 and 1")
        
        if config.vae_sparsity < 0 or config.vae_sparsity > 1:
            warnings.append("VAE sparsity should be between 0 and 1")
        
        # Check layer removal indices
        if config.text_encoder_layers_to_remove:
            if any(idx < 0 for idx in config.text_encoder_layers_to_remove):
                warnings.append("Text encoder layer indices should be non-negative")
        
        if config.transformer_layers_to_remove:
            if any(idx < 0 for idx in config.transformer_layers_to_remove):
                warnings.append("Transformer layer indices should be non-negative")
        
        # Check memory target
        if config.target_memory_gb <= 0:
            warnings.append("Target memory should be positive")
        
        # Check quality loss threshold
        if config.max_quality_loss < 0 or config.max_quality_loss > 1:
            warnings.append("Max quality loss should be between 0 and 1")
        
        return warnings
    
    def export_config(self, name: str, filepath: str) -> bool:
        """Export a configuration to a file."""
        config = self.get_config(name)
        if config is None:
            return False
        
        try:
            with open(filepath, 'w') as f:
                json.dump(config.to_dict(), f, indent=2)
            self.logger.log_info(f"Configuration '{name}' exported to {filepath}")
            return True
        except Exception as e:
            self.logger.log_error(f"Error exporting configuration: {e}")
            return False
    
    def import_config(self, name: str, filepath: str) -> bool:
        """Import a configuration from a file."""
        try:
            with open(filepath, 'r') as f:
                config_data = json.load(f)
            
            config = PruningConfig.from_dict(config_data)
            return self.save_config(name, config)
        except Exception as e:
            self.logger.log_error(f"Error importing configuration: {e}")
            return False
    
    def get_config_info(self, name: str) -> Optional[Dict[str, Any]]:
        """Get information about a configuration."""
        if name in self.configs:
            return self.configs[name]
        return None
    
    def search_configs(self, criteria: Dict[str, Any]) -> List[str]:
        """Search configurations based on criteria."""
        matching_configs = []
        
        for name, config_info in self.configs.items():
            config_data = config_info['config']
            match = True
            
            for key, value in criteria.items():
                if key not in config_data or config_data[key] != value:
                    match = False
                    break
            
            if match:
                matching_configs.append(name)
        
        return matching_configs
