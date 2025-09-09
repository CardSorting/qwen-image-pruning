"""
Real implementation of model validation utilities.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from ..core.interfaces import ILogger


class ModelValidator:
    """Real implementation of model validation utilities."""
    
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
    
    def validate_model_structure(self, model: nn.Module) -> Dict[str, Any]:
        """
        Validate the structure of a model.
        
        Args:
            model: Model to validate
            
        Returns:
            Dictionary with validation results
        """
        self.logger.log_info("Validating model structure")
        
        validation_result = {
            'is_valid': True,
            'warnings': [],
            'errors': [],
            'structure_info': {},
            'component_analysis': {}
        }
        
        try:
            # Check basic model properties
            total_params = sum(p.numel() for p in model.parameters())
            if total_params == 0:
                validation_result['errors'].append("Model has no parameters")
                validation_result['is_valid'] = False
            
            # Analyze model components
            components = self._analyze_model_components(model)
            validation_result['component_analysis'] = components
            
            # Check for required components (for Qwen-Image models)
            required_components = ['text_encoder', 'unet', 'vae']
            missing_components = []
            
            for component in required_components:
                if not hasattr(model, component):
                    missing_components.append(component)
            
            if missing_components:
                validation_result['warnings'].append(f"Missing components: {missing_components}")
            
            # Check parameter consistency
            param_consistency = self._check_parameter_consistency(model)
            validation_result['structure_info']['parameter_consistency'] = param_consistency
            
            # Check for NaN or infinite values
            nan_check = self._check_for_nan_inf(model)
            if nan_check['has_nan'] or nan_check['has_inf']:
                validation_result['errors'].append("Model contains NaN or infinite values")
                validation_result['is_valid'] = False
            
            validation_result['structure_info']['nan_inf_check'] = nan_check
            
            self.logger.log_info(f"Model structure validation completed. Valid: {validation_result['is_valid']}")
            return validation_result
            
        except Exception as e:
            validation_result['errors'].append(f"Validation error: {e}")
            validation_result['is_valid'] = False
            self.logger.log_error(f"Error validating model structure: {e}")
            return validation_result
    
    def _analyze_model_components(self, model: nn.Module) -> Dict[str, Any]:
        """Analyze model components in detail."""
        components = {}
        
        try:
            for name, module in model.named_modules():
                if len(list(module.children())) == 0:  # Leaf modules
                    component_type = name.split('.')[0] if '.' in name else 'other'
                    
                    if component_type not in components:
                        components[component_type] = {
                            'count': 0,
                            'total_parameters': 0,
                            'modules': []
                        }
                    
                    param_count = sum(p.numel() for p in module.parameters())
                    components[component_type]['count'] += 1
                    components[component_type]['total_parameters'] += param_count
                    components[component_type]['modules'].append({
                        'name': name,
                        'type': type(module).__name__,
                        'parameters': param_count,
                        'shape': [list(p.shape) for p in module.parameters()]
                    })
            
            return components
            
        except Exception as e:
            self.logger.log_warning(f"Error analyzing components: {e}")
            return {}
    
    def _check_parameter_consistency(self, model: nn.Module) -> Dict[str, Any]:
        """Check parameter consistency across the model."""
        consistency_info = {
            'device_consistency': True,
            'dtype_consistency': True,
            'device_distribution': {},
            'dtype_distribution': {},
            'shape_consistency': True
        }
        
        try:
            devices = set()
            dtypes = set()
            device_counts = {}
            dtype_counts = {}
            
            for name, param in model.named_parameters():
                device = str(param.device)
                dtype = str(param.dtype)
                
                devices.add(device)
                dtypes.add(dtype)
                
                device_counts[device] = device_counts.get(device, 0) + 1
                dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
            
            consistency_info['device_distribution'] = device_counts
            consistency_info['dtype_distribution'] = dtype_counts
            
            # Check for consistency
            if len(devices) > 1:
                consistency_info['device_consistency'] = False
                self.logger.log_warning("Model parameters are on different devices")
            
            if len(dtypes) > 1:
                consistency_info['dtype_consistency'] = False
                self.logger.log_warning("Model parameters have different data types")
            
            return consistency_info
            
        except Exception as e:
            self.logger.log_warning(f"Error checking parameter consistency: {e}")
            return consistency_info
    
    def _check_for_nan_inf(self, model: nn.Module) -> Dict[str, bool]:
        """Check for NaN or infinite values in model parameters."""
        nan_inf_check = {
            'has_nan': False,
            'has_inf': False,
            'nan_parameters': [],
            'inf_parameters': []
        }
        
        try:
            for name, param in model.named_parameters():
                if torch.isnan(param).any():
                    nan_inf_check['has_nan'] = True
                    nan_inf_check['nan_parameters'].append(name)
                
                if torch.isinf(param).any():
                    nan_inf_check['has_inf'] = True
                    nan_inf_check['inf_parameters'].append(name)
            
            return nan_inf_check
            
        except Exception as e:
            self.logger.log_warning(f"Error checking for NaN/Inf: {e}")
            return nan_inf_check
    
    def validate_model_functionality(self, model: nn.Module, test_inputs: List[Any]) -> Dict[str, Any]:
        """
        Validate model functionality with test inputs.
        
        Args:
            model: Model to validate
            test_inputs: List of test inputs
            
        Returns:
            Dictionary with functionality validation results
        """
        self.logger.log_info("Validating model functionality")
        
        validation_result = {
            'is_functional': True,
            'successful_inferences': 0,
            'failed_inferences': 0,
            'inference_errors': [],
            'output_analysis': {},
            'performance_metrics': {}
        }
        
        if not test_inputs:
            validation_result['is_functional'] = False
            validation_result['inference_errors'].append("No test inputs provided")
            return validation_result
        
        model.eval()
        
        try:
            for i, test_input in enumerate(test_inputs):
                try:
                    with torch.no_grad():
                        output = self._run_inference(model, test_input)
                    
                    validation_result['successful_inferences'] += 1
                    
                    # Analyze output
                    output_analysis = self._analyze_output(output)
                    validation_result['output_analysis'][f'input_{i}'] = output_analysis
                    
                except Exception as e:
                    validation_result['failed_inferences'] += 1
                    validation_result['inference_errors'].append(f"Input {i}: {str(e)}")
                    self.logger.log_warning(f"Inference failed for input {i}: {e}")
            
            # Calculate success rate
            total_inferences = validation_result['successful_inferences'] + validation_result['failed_inferences']
            success_rate = validation_result['successful_inferences'] / total_inferences if total_inferences > 0 else 0.0
            
            validation_result['success_rate'] = success_rate
            validation_result['is_functional'] = success_rate > 0.5  # At least 50% success rate
            
            self.logger.log_info(f"Functionality validation completed. Success rate: {success_rate:.2%}")
            return validation_result
            
        except Exception as e:
            validation_result['is_functional'] = False
            validation_result['inference_errors'].append(f"Validation error: {str(e)}")
            self.logger.log_error(f"Error validating functionality: {e}")
            return validation_result
    
    def _run_inference(self, model: nn.Module, test_input: Any) -> Any:
        """Run inference with a test input."""
        try:
            if isinstance(test_input, torch.Tensor):
                return model(test_input)
            elif isinstance(test_input, str) and hasattr(model, 'generate'):
                # For text-to-image models
                return model.generate(
                    prompt=test_input,
                    num_inference_steps=5,  # Minimal steps for validation
                    height=256,
                    width=256
                )
            elif isinstance(test_input, dict):
                return model(**test_input)
            else:
                # Create dummy input
                dummy_input = torch.randn(1, 1000)
                return model(dummy_input)
                
        except Exception as e:
            raise RuntimeError(f"Inference failed: {e}")
    
    def _analyze_output(self, output: Any) -> Dict[str, Any]:
        """Analyze model output."""
        analysis = {
            'output_type': type(output).__name__,
            'is_valid': True,
            'shape': None,
            'value_range': None,
            'has_nan': False,
            'has_inf': False
        }
        
        try:
            if isinstance(output, torch.Tensor):
                analysis['shape'] = list(output.shape)
                analysis['value_range'] = {
                    'min': output.min().item(),
                    'max': output.max().item(),
                    'mean': output.mean().item()
                }
                analysis['has_nan'] = torch.isnan(output).any().item()
                analysis['has_inf'] = torch.isinf(output).any().item()
                
                if analysis['has_nan'] or analysis['has_inf']:
                    analysis['is_valid'] = False
            
            elif hasattr(output, 'images') and output.images:
                analysis['num_images'] = len(output.images)
                analysis['image_size'] = output.images[0].size if output.images else None
            
            elif isinstance(output, dict):
                analysis['keys'] = list(output.keys())
                if 'images' in output:
                    analysis['num_images'] = len(output['images']) if output['images'] else 0
            
            return analysis
            
        except Exception as e:
            analysis['is_valid'] = False
            analysis['error'] = str(e)
            return analysis
    
    def validate_model_after_pruning(self, original_model: nn.Module, 
                                   pruned_model: nn.Module) -> Dict[str, Any]:
        """
        Validate model after pruning by comparing with original.
        
        Args:
            original_model: Original model
            pruned_model: Pruned model
            
        Returns:
            Dictionary with pruning validation results
        """
        self.logger.log_info("Validating model after pruning")
        
        validation_result = {
            'pruning_successful': True,
            'parameter_reduction': 0.0,
            'structure_preserved': True,
            'functionality_preserved': True,
            'warnings': [],
            'errors': []
        }
        
        try:
            # Compare parameter counts
            original_params = sum(p.numel() for p in original_model.parameters())
            pruned_params = sum(p.numel() for p in pruned_model.parameters())
            
            if original_params > 0:
                validation_result['parameter_reduction'] = (original_params - pruned_params) / original_params
            
            # Check if pruning actually reduced parameters
            if pruned_params >= original_params:
                validation_result['warnings'].append("No parameter reduction achieved")
            
            # Validate structure preservation
            structure_validation = self.validate_model_structure(pruned_model)
            if not structure_validation['is_valid']:
                validation_result['structure_preserved'] = False
                validation_result['errors'].extend(structure_validation['errors'])
            
            # Test functionality with simple inputs
            test_inputs = [torch.randn(1, 1000)]  # Simple test input
            
            original_functionality = self.validate_model_functionality(original_model, test_inputs)
            pruned_functionality = self.validate_model_functionality(pruned_model, test_inputs)
            
            # Compare functionality
            if (original_functionality['success_rate'] - pruned_functionality['success_rate']) > 0.2:
                validation_result['functionality_preserved'] = False
                validation_result['warnings'].append("Significant functionality loss detected")
            
            validation_result['original_success_rate'] = original_functionality['success_rate']
            validation_result['pruned_success_rate'] = pruned_functionality['success_rate']
            
            # Overall validation
            validation_result['pruning_successful'] = (
                validation_result['structure_preserved'] and 
                validation_result['functionality_preserved'] and
                validation_result['parameter_reduction'] > 0
            )
            
            self.logger.log_info(f"Pruning validation completed. Successful: {validation_result['pruning_successful']}")
            return validation_result
            
        except Exception as e:
            validation_result['pruning_successful'] = False
            validation_result['errors'].append(f"Validation error: {e}")
            self.logger.log_error(f"Error validating pruned model: {e}")
            return validation_result
    
    def generate_validation_report(self, validation_results: Dict[str, Any]) -> str:
        """Generate a human-readable validation report."""
        report = []
        report.append("=" * 60)
        report.append("MODEL VALIDATION REPORT")
        report.append("=" * 60)
        
        # Structure validation
        if 'structure' in validation_results:
            structure = validation_results['structure']
            report.append(f"\nStructure Validation: {'PASS' if structure['is_valid'] else 'FAIL'}")
            
            if structure['errors']:
                report.append("Errors:")
                for error in structure['errors']:
                    report.append(f"  - {error}")
            
            if structure['warnings']:
                report.append("Warnings:")
                for warning in structure['warnings']:
                    report.append(f"  - {warning}")
        
        # Functionality validation
        if 'functionality' in validation_results:
            functionality = validation_results['functionality']
            report.append(f"\nFunctionality Validation: {'PASS' if functionality['is_functional'] else 'FAIL'}")
            report.append(f"Success Rate: {functionality.get('success_rate', 0):.2%}")
            report.append(f"Successful Inferences: {functionality.get('successful_inferences', 0)}")
            report.append(f"Failed Inferences: {functionality.get('failed_inferences', 0)}")
        
        # Pruning validation
        if 'pruning' in validation_results:
            pruning = validation_results['pruning']
            report.append(f"\nPruning Validation: {'PASS' if pruning['pruning_successful'] else 'FAIL'}")
            report.append(f"Parameter Reduction: {pruning.get('parameter_reduction', 0):.2%}")
            report.append(f"Structure Preserved: {'YES' if pruning.get('structure_preserved', False) else 'NO'}")
            report.append(f"Functionality Preserved: {'YES' if pruning.get('functionality_preserved', False) else 'NO'}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)
