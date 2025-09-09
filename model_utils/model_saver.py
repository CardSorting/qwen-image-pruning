"""
Real implementation of model saving utilities.
"""

import torch
import torch.nn as nn
import os
import json
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from datetime import datetime
from ..core.interfaces import ILogger


class ModelSaver:
    """Real implementation of model saving with comprehensive metadata."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._create_default_logger()
        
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
    
    def save_model(self, model: nn.Module, output_path: str, 
                   config: Optional[Dict[str, Any]] = None,
                   metadata: Optional[Dict[str, Any]] = None,
                   save_format: str = "auto") -> bool:
        """
        Save model with comprehensive metadata and multiple format support.
        
        Args:
            model: Model to save
            output_path: Output directory path
            config: Model configuration
            metadata: Additional metadata
            save_format: Save format ("auto", "pytorch", "safetensors", "diffusers")
            
        Returns:
            True if successful, False otherwise
        """
        self.logger.log_info(f"Saving model to {output_path}")
        
        try:
            # Create output directory
            os.makedirs(output_path, exist_ok=True)
            
            # Determine save format
            if save_format == "auto":
                save_format = self._determine_best_format(model)
            
            # Save model based on format
            if save_format == "diffusers":
                success = self._save_diffusers_format(model, output_path, config, metadata)
            elif save_format == "safetensors":
                success = self._save_safetensors_format(model, output_path, config, metadata)
            elif save_format == "pytorch":
                success = self._save_pytorch_format(model, output_path, config, metadata)
            else:
                raise ValueError(f"Unsupported save format: {save_format}")
            
            if success:
                # Save additional metadata
                self._save_metadata(model, output_path, config, metadata)
                self.logger.log_info("Model saved successfully")
                return True
            else:
                self.logger.log_error("Failed to save model")
                return False
                
        except Exception as e:
            self.logger.log_error(f"Error saving model: {e}")
            return False
    
    def _determine_best_format(self, model: nn.Module) -> str:
        """Determine the best save format for the model."""
        try:
            # Check if it's a diffusion pipeline
            if hasattr(model, 'text_encoder') and hasattr(model, 'unet'):
                return "diffusers"
            
            # Check if safetensors is available
            try:
                from safetensors.torch import save_file
                return "safetensors"
            except ImportError:
                return "pytorch"
                
        except Exception as e:
            self.logger.log_warning(f"Error determining format: {e}")
            return "pytorch"
    
    def _save_diffusers_format(self, model: nn.Module, output_path: str, 
                              config: Optional[Dict[str, Any]], 
                              metadata: Optional[Dict[str, Any]]) -> bool:
        """Save model in diffusers format."""
        try:
            if hasattr(model, 'save_pretrained'):
                # Save using diffusers save_pretrained method
                model.save_pretrained(
                    output_path,
                    safe_serialization=True
                )
                return True
            else:
                self.logger.log_warning("Model does not support diffusers format")
                return False
                
        except Exception as e:
            self.logger.log_error(f"Error saving in diffusers format: {e}")
            return False
    
    def _save_safetensors_format(self, model: nn.Module, output_path: str, 
                                config: Optional[Dict[str, Any]], 
                                metadata: Optional[Dict[str, Any]]) -> bool:
        """Save model in safetensors format."""
        try:
            from safetensors.torch import save_file
            
            # Get state dict
            state_dict = model.state_dict()
            
            # Save state dict
            safetensors_path = os.path.join(output_path, "model.safetensors")
            save_file(state_dict, safetensors_path)
            
            # Save config if provided
            if config:
                config_path = os.path.join(output_path, "config.json")
                with open(config_path, 'w') as f:
                    json.dump(config, f, indent=2)
            
            return True
            
        except ImportError:
            self.logger.log_warning("Safetensors not available, falling back to PyTorch format")
            return self._save_pytorch_format(model, output_path, config, metadata)
        except Exception as e:
            self.logger.log_error(f"Error saving in safetensors format: {e}")
            return False
    
    def _save_pytorch_format(self, model: nn.Module, output_path: str, 
                            config: Optional[Dict[str, Any]], 
                            metadata: Optional[Dict[str, Any]]) -> bool:
        """Save model in PyTorch format."""
        try:
            # Save state dict
            state_dict_path = os.path.join(output_path, "pytorch_model.bin")
            torch.save(model.state_dict(), state_dict_path)
            
            # Save config if provided
            if config:
                config_path = os.path.join(output_path, "config.json")
                with open(config_path, 'w') as f:
                    json.dump(config, f, indent=2)
            
            return True
            
        except Exception as e:
            self.logger.log_error(f"Error saving in PyTorch format: {e}")
            return False
    
    def _save_metadata(self, model: nn.Module, output_path: str, 
                      config: Optional[Dict[str, Any]], 
                      metadata: Optional[Dict[str, Any]]) -> None:
        """Save comprehensive metadata about the model."""
        try:
            # Collect model information
            model_info = {
                'model_type': type(model).__name__,
                'total_parameters': sum(p.numel() for p in model.parameters()),
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'model_size_mb': sum(p.numel() for p in model.parameters()) * 2 / (1024 * 1024),  # Assuming float16
                'device': str(next(model.parameters()).device) if list(model.parameters()) else 'unknown',
                'dtype': str(next(model.parameters()).dtype) if list(model.parameters()) else 'unknown'
            }
            
            # Add component information
            components = {}
            for name, module in model.named_modules():
                if len(list(module.children())) == 0:  # Leaf modules
                    component_type = name.split('.')[0] if '.' in name else 'other'
                    if component_type not in components:
                        components[component_type] = []
                    components[component_type].append({
                        'name': name,
                        'type': type(module).__name__,
                        'parameters': sum(p.numel() for p in module.parameters())
                    })
            model_info['components'] = components
            
            # Create metadata dictionary
            full_metadata = {
                'model_info': model_info,
                'config': config or {},
                'metadata': metadata or {},
                'save_timestamp': datetime.now().isoformat(),
                'save_format': self._determine_best_format(model),
                'pytorch_version': torch.__version__,
                'python_version': f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}"
            }
            
            # Save metadata
            metadata_path = os.path.join(output_path, "model_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(full_metadata, f, indent=2)
            
            self.logger.log_info("Model metadata saved")
            
        except Exception as e:
            self.logger.log_warning(f"Error saving metadata: {e}")
    
    def save_pruning_metadata(self, output_path: str, pruning_config: Dict[str, Any], 
                             pruning_result: Dict[str, Any], 
                             pruning_history: List[Dict[str, Any]]) -> None:
        """Save pruning-specific metadata."""
        try:
            pruning_metadata = {
                'pruning_config': pruning_config,
                'pruning_result': pruning_result,
                'pruning_history': pruning_history,
                'pruning_timestamp': datetime.now().isoformat(),
                'pruning_version': '1.0.0'  # Version of the pruning system
            }
            
            metadata_path = os.path.join(output_path, "pruning_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(pruning_metadata, f, indent=2)
            
            self.logger.log_info("Pruning metadata saved")
            
        except Exception as e:
            self.logger.log_error(f"Error saving pruning metadata: {e}")
    
    def save_model_analysis(self, output_path: str, analysis: Dict[str, Any]) -> None:
        """Save model analysis results."""
        try:
            analysis_metadata = {
                'analysis': analysis,
                'analysis_timestamp': datetime.now().isoformat(),
                'analysis_version': '1.0.0'
            }
            
            analysis_path = os.path.join(output_path, "model_analysis.json")
            with open(analysis_path, 'w') as f:
                json.dump(analysis_metadata, f, indent=2)
            
            self.logger.log_info("Model analysis saved")
            
        except Exception as e:
            self.logger.log_error(f"Error saving model analysis: {e}")
    
    def create_model_archive(self, model_path: str, archive_path: str) -> bool:
        """Create a compressed archive of the model."""
        try:
            import shutil
            
            # Create archive
            shutil.make_archive(
                archive_path.replace('.zip', '').replace('.tar.gz', ''),
                'zip',
                model_path
            )
            
            self.logger.log_info(f"Model archive created: {archive_path}")
            return True
            
        except Exception as e:
            self.logger.log_error(f"Error creating model archive: {e}")
            return False
    
    def verify_saved_model(self, model_path: str) -> Dict[str, Any]:
        """Verify that the saved model is complete and valid."""
        verification_result = {
            'is_valid': True,
            'missing_files': [],
            'corrupted_files': [],
            'warnings': [],
            'file_sizes': {}
        }
        
        try:
            # Check for essential files
            essential_files = ['config.json', 'model_metadata.json']
            
            for file_name in essential_files:
                file_path = os.path.join(model_path, file_name)
                if not os.path.exists(file_path):
                    verification_result['missing_files'].append(file_name)
                    verification_result['is_valid'] = False
                else:
                    # Check file size
                    file_size = os.path.getsize(file_path)
                    verification_result['file_sizes'][file_name] = file_size
                    
                    if file_size == 0:
                        verification_result['corrupted_files'].append(file_name)
                        verification_result['is_valid'] = False
            
            # Check for model files
            model_files = ['pytorch_model.bin', 'model.safetensors']
            found_model_file = False
            
            for model_file in model_files:
                model_file_path = os.path.join(model_path, model_file)
                if os.path.exists(model_file_path):
                    found_model_file = True
                    file_size = os.path.getsize(model_file_path)
                    verification_result['file_sizes'][model_file] = file_size
                    
                    if file_size == 0:
                        verification_result['corrupted_files'].append(model_file)
                        verification_result['is_valid'] = False
            
            if not found_model_file:
                verification_result['missing_files'].append('model_file')
                verification_result['is_valid'] = False
            
            # Try to load and validate config
            config_path = os.path.join(model_path, 'config.json')
            if os.path.exists(config_path):
                try:
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                    verification_result['config_valid'] = True
                except json.JSONDecodeError:
                    verification_result['corrupted_files'].append('config.json')
                    verification_result['is_valid'] = False
            
            self.logger.log_info(f"Model verification completed. Valid: {verification_result['is_valid']}")
            return verification_result
            
        except Exception as e:
            self.logger.log_error(f"Error verifying saved model: {e}")
            verification_result['is_valid'] = False
            verification_result['error'] = str(e)
            return verification_result
