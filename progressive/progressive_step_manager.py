"""
Real implementation of progressive pruning step management.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import time
from datetime import datetime
from ..core.interfaces import ILogger
from ..core.types import PruningConfig, PruningStrategy, PruningResult


class ProgressiveStepManager:
    """Real implementation of progressive pruning step management."""
    
    def __init__(self, logger: Optional[ILogger] = None):
        self.logger = logger or self._create_default_logger()
        self.step_history = []
        self.current_step = 0
        self.start_time = None
        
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
    
    def start_progressive_pruning(self, total_steps: int, base_config: PruningConfig) -> None:
        """Start a progressive pruning session."""
        self.logger.log_info(f"Starting progressive pruning with {total_steps} steps")
        
        self.step_history = []
        self.current_step = 0
        self.start_time = datetime.now()
        
        # Initialize step history
        self.step_history.append({
            'step': 0,
            'timestamp': self.start_time.isoformat(),
            'config': base_config.to_dict(),
            'status': 'started',
            'metrics': None,
            'duration_seconds': 0.0
        })
    
    def execute_step(self, step: int, model: nn.Module, step_config: PruningConfig,
                    pruner_func) -> Tuple[PruningResult, Dict[str, Any]]:
        """
        Execute a single progressive pruning step.
        
        Args:
            step: Current step number
            model: Model to prune
            step_config: Configuration for this step
            pruner_func: Function to perform pruning
            
        Returns:
            Tuple of (pruning_result, step_metrics)
        """
        self.logger.log_info(f"Executing progressive step {step}")
        
        step_start_time = time.time()
        step_metrics = {
            'step': step,
            'start_time': datetime.now().isoformat(),
            'config': step_config.to_dict(),
            'success': False,
            'error': None,
            'duration_seconds': 0.0,
            'model_size_before': 0,
            'model_size_after': 0,
            'parameters_removed': 0,
            'memory_saved_gb': 0.0
        }
        
        try:
            # Record model size before pruning
            step_metrics['model_size_before'] = sum(p.numel() for p in model.parameters())
            
            # Execute pruning
            result = pruner_func(model, step_config)
            
            # Record results
            step_metrics['success'] = result.success
            step_metrics['error'] = result.error_message if not result.success else None
            
            if result.success and result.pruned_model is not None:
                # Record model size after pruning
                step_metrics['model_size_after'] = sum(p.numel() for p in result.pruned_model.parameters())
                step_metrics['parameters_removed'] = (
                    step_metrics['model_size_before'] - step_metrics['model_size_after']
                )
                
                # Estimate memory saved
                bytes_per_param = 2 if step_config.method.name == 'MAGNITUDE' else 4
                step_metrics['memory_saved_gb'] = (
                    step_metrics['parameters_removed'] * bytes_per_param / (1024**3)
                )
            
            # Record duration
            step_metrics['duration_seconds'] = time.time() - step_start_time
            
            # Add to history
            self.step_history.append(step_metrics)
            self.current_step = step
            
            self.logger.log_info(f"Step {step} completed in {step_metrics['duration_seconds']:.2f}s")
            return result, step_metrics
            
        except Exception as e:
            step_metrics['success'] = False
            step_metrics['error'] = str(e)
            step_metrics['duration_seconds'] = time.time() - step_start_time
            
            self.step_history.append(step_metrics)
            self.logger.log_error(f"Step {step} failed: {e}")
            
            # Return a failed result
            failed_result = PruningResult(
                success=False,
                error_message=str(e)
            )
            return failed_result, step_metrics
    
    def should_continue_pruning(self, step: int, quality_score: float, 
                              max_quality_loss: float) -> Tuple[bool, str]:
        """
        Determine if pruning should continue based on quality metrics.
        
        Args:
            step: Current step number
            quality_score: Current quality score
            max_quality_loss: Maximum acceptable quality loss
            
        Returns:
            Tuple of (should_continue, reason)
        """
        # Check quality threshold
        if quality_score < (1.0 - max_quality_loss):
            return False, f"Quality loss too high: {1.0 - quality_score:.3f} > {max_quality_loss:.3f}"
        
        # Check if we've had too many consecutive failures
        recent_failures = 0
        for i in range(max(0, len(self.step_history) - 3), len(self.step_history)):
            if i < len(self.step_history) and not self.step_history[i].get('success', True):
                recent_failures += 1
        
        if recent_failures >= 3:
            return False, f"Too many consecutive failures: {recent_failures}"
        
        # Check if we're making progress
        if len(self.step_history) >= 2:
            recent_steps = self.step_history[-2:]
            if all(step.get('success', False) for step in recent_steps):
                # Check if we're still removing parameters
                if (recent_steps[-1].get('parameters_removed', 0) < 
                    recent_steps[-2].get('parameters_removed', 0) * 0.1):
                    return False, "Insufficient progress in parameter reduction"
        
        return True, "Continuing pruning"
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """Get a summary of the progressive pruning progress."""
        if not self.step_history:
            return {'status': 'not_started'}
        
        total_steps = len(self.step_history) - 1  # Exclude initial step
        successful_steps = sum(1 for step in self.step_history[1:] if step.get('success', False))
        failed_steps = total_steps - successful_steps
        
        total_parameters_removed = sum(
            step.get('parameters_removed', 0) for step in self.step_history[1:]
        )
        total_memory_saved = sum(
            step.get('memory_saved_gb', 0.0) for step in self.step_history[1:]
        )
        total_duration = sum(
            step.get('duration_seconds', 0.0) for step in self.step_history[1:]
        )
        
        # Calculate current quality if available
        current_quality = 1.0
        if self.step_history:
            last_step = self.step_history[-1]
            if 'quality_score' in last_step:
                current_quality = last_step['quality_score']
        
        summary = {
            'status': 'in_progress' if self.current_step > 0 else 'completed',
            'total_steps': total_steps,
            'successful_steps': successful_steps,
            'failed_steps': failed_steps,
            'success_rate': successful_steps / total_steps if total_steps > 0 else 0.0,
            'total_parameters_removed': total_parameters_removed,
            'total_memory_saved_gb': total_memory_saved,
            'total_duration_seconds': total_duration,
            'current_quality': current_quality,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'current_step': self.current_step
        }
        
        return summary
    
    def get_step_details(self, step: int) -> Optional[Dict[str, Any]]:
        """Get detailed information about a specific step."""
        if 0 <= step < len(self.step_history):
            return self.step_history[step]
        return None
    
    def get_failed_steps(self) -> List[Dict[str, Any]]:
        """Get all failed steps."""
        return [step for step in self.step_history[1:] if not step.get('success', True)]
    
    def get_successful_steps(self) -> List[Dict[str, Any]]:
        """Get all successful steps."""
        return [step for step in self.step_history[1:] if step.get('success', False)]
    
    def estimate_remaining_steps(self, target_memory_gb: float, 
                               current_memory_gb: float) -> int:
        """Estimate remaining steps needed to reach target memory."""
        if not self.step_history or len(self.step_history) < 2:
            return 0
        
        # Calculate average memory reduction per step
        successful_steps = self.get_successful_steps()
        if not successful_steps:
            return 0
        
        avg_memory_reduction = sum(
            step.get('memory_saved_gb', 0.0) for step in successful_steps
        ) / len(successful_steps)
        
        if avg_memory_reduction <= 0:
            return 0
        
        remaining_memory = current_memory_gb - target_memory_gb
        estimated_steps = int(remaining_memory / avg_memory_reduction)
        
        return max(0, estimated_steps)
    
    def finish_progressive_pruning(self, final_model: nn.Module) -> Dict[str, Any]:
        """Finish the progressive pruning session."""
        self.logger.log_info("Finishing progressive pruning session")
        
        end_time = datetime.now()
        total_duration = (end_time - self.start_time).total_seconds() if self.start_time else 0.0
        
        final_summary = self.get_progress_summary()
        final_summary.update({
            'status': 'completed',
            'end_time': end_time.isoformat(),
            'total_duration_seconds': total_duration,
            'final_model_parameters': sum(p.numel() for p in final_model.parameters()),
            'final_model_memory_gb': sum(p.numel() for p in final_model.parameters()) * 2 / (1024**3)
        })
        
        # Add final step to history
        self.step_history.append({
            'step': 'final',
            'timestamp': end_time.isoformat(),
            'status': 'completed',
            'summary': final_summary,
            'duration_seconds': total_duration
        })
        
        return final_summary
