"""
Preset configurations for Qwen-Image pruning.
Provides pre-configured pruning strategies for different use cases.
"""

from typing import Dict, Any
from ..core.types import PruningConfig, PruningStrategy, PruningMethod


def create_pruning_presets() -> Dict[str, PruningConfig]:
    """Create predefined pruning configurations for different scenarios."""
    
    presets = {
        "conservative": PruningConfig(
            strategy=PruningStrategy.HYBRID,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=[],
            transformer_layers_to_remove=[],
            attention_heads_to_remove={},
            text_encoder_sparsity=0.05,
            transformer_sparsity=0.1,
            vae_sparsity=0.02,
            target_memory_gb=8.0,
            max_quality_loss=0.05,
            preserve_important_heads=True,
            preserve_important_layers=True,
            adaptive_pruning=False,
            fine_tune_after_pruning=False
        ),
        
        "moderate": PruningConfig(
            strategy=PruningStrategy.HYBRID,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=[10, 18],
            transformer_layers_to_remove=[20, 40],
            attention_heads_to_remove={},
            text_encoder_sparsity=0.2,
            transformer_sparsity=0.3,
            vae_sparsity=0.1,
            target_memory_gb=5.0,
            max_quality_loss=0.1,
            preserve_important_heads=True,
            preserve_important_layers=True,
            adaptive_pruning=False,
            fine_tune_after_pruning=False
        ),
        
        "aggressive": PruningConfig(
            strategy=PruningStrategy.HYBRID,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=[7, 14, 21],
            transformer_layers_to_remove=[15, 30, 45],
            attention_heads_to_remove={
                0: [4, 8, 12, 16, 20],
                10: [2, 6, 10, 14, 18]
            },
            text_encoder_sparsity=0.4,
            transformer_sparsity=0.5,
            vae_sparsity=0.2,
            target_memory_gb=3.0,
            max_quality_loss=0.15,
            preserve_important_heads=False,
            preserve_important_layers=False,
            adaptive_pruning=True,
            fine_tune_after_pruning=False
        ),
        
        "extreme": PruningConfig(
            strategy=PruningStrategy.HYBRID,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=list(range(5, 23, 2)),
            transformer_layers_to_remove=list(range(10, 50, 5)),
            attention_heads_to_remove={
                i: list(range(4, 24, 4)) for i in range(0, 60, 10)
            },
            text_encoder_sparsity=0.6,
            transformer_sparsity=0.7,
            vae_sparsity=0.3,
            target_memory_gb=1.5,
            max_quality_loss=0.25,
            preserve_important_heads=False,
            preserve_important_layers=False,
            adaptive_pruning=True,
            fine_tune_after_pruning=True
        ),
        
        "structured_only": PruningConfig(
            strategy=PruningStrategy.STRUCTURED,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=[5, 10, 15, 20, 25],
            transformer_layers_to_remove=[10, 20, 30, 40, 50],
            attention_heads_to_remove={
                i: list(range(2, 24, 3)) for i in range(0, 60, 5)
            },
            text_encoder_sparsity=0.0,
            transformer_sparsity=0.0,
            vae_sparsity=0.0,
            target_memory_gb=4.0,
            max_quality_loss=0.2,
            preserve_important_heads=True,
            preserve_important_layers=True,
            adaptive_pruning=False,
            fine_tune_after_pruning=False
        ),
        
        "unstructured_only": PruningConfig(
            strategy=PruningStrategy.UNSTRUCTURED,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=[],
            transformer_layers_to_remove=[],
            attention_heads_to_remove={},
            text_encoder_sparsity=0.5,
            transformer_sparsity=0.6,
            vae_sparsity=0.3,
            target_memory_gb=3.0,
            max_quality_loss=0.15,
            preserve_important_heads=False,
            preserve_important_layers=False,
            adaptive_pruning=False,
            fine_tune_after_pruning=False
        ),
        
        "progressive": PruningConfig(
            strategy=PruningStrategy.PROGRESSIVE,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=[],
            transformer_layers_to_remove=[],
            attention_heads_to_remove={},
            text_encoder_sparsity=0.0,
            transformer_sparsity=0.0,
            vae_sparsity=0.0,
            progressive_steps=10,
            evaluation_interval=2,
            target_memory_gb=4.0,
            max_quality_loss=0.1,
            preserve_important_heads=True,
            preserve_important_layers=True,
            adaptive_pruning=True,
            fine_tune_after_pruning=False
        ),
        
        "gpu_4gb": PruningConfig(
            strategy=PruningStrategy.HYBRID,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=[8, 16, 24],
            transformer_layers_to_remove=[12, 24, 36, 48],
            attention_heads_to_remove={
                i: list(range(3, 24, 4)) for i in range(0, 60, 8)
            },
            text_encoder_sparsity=0.3,
            transformer_sparsity=0.4,
            vae_sparsity=0.15,
            target_memory_gb=2.0,
            max_quality_loss=0.2,
            preserve_important_heads=False,
            preserve_important_layers=False,
            adaptive_pruning=True,
            fine_tune_after_pruning=False
        ),
        
        "gpu_8gb": PruningConfig(
            strategy=PruningStrategy.HYBRID,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=[6, 12, 18],
            transformer_layers_to_remove=[15, 30, 45],
            attention_heads_to_remove={
                i: list(range(2, 24, 3)) for i in range(0, 60, 10)
            },
            text_encoder_sparsity=0.2,
            transformer_sparsity=0.3,
            vae_sparsity=0.1,
            target_memory_gb=4.0,
            max_quality_loss=0.15,
            preserve_important_heads=True,
            preserve_important_layers=True,
            adaptive_pruning=False,
            fine_tune_after_pruning=False
        ),
        
        "gpu_16gb": PruningConfig(
            strategy=PruningStrategy.HYBRID,
            method=PruningMethod.MAGNITUDE,
            text_encoder_layers_to_remove=[4, 8, 12, 16, 20],
            transformer_layers_to_remove=[20, 40],
            attention_heads_to_remove={
                i: list(range(1, 24, 2)) for i in range(0, 60, 15)
            },
            text_encoder_sparsity=0.1,
            transformer_sparsity=0.2,
            vae_sparsity=0.05,
            target_memory_gb=8.0,
            max_quality_loss=0.1,
            preserve_important_heads=True,
            preserve_important_layers=True,
            adaptive_pruning=False,
            fine_tune_after_pruning=False
        )
    }
    
    return presets


def get_preset_config(preset_name: str) -> PruningConfig:
    """Get a specific preset configuration."""
    presets = create_pruning_presets()
    if preset_name in presets:
        return presets[preset_name]
    else:
        raise ValueError(f"Unknown preset: {preset_name}. Available presets: {list(presets.keys())}")


def get_preset_descriptions() -> Dict[str, str]:
    """Get descriptions for all preset configurations."""
    return {
        "conservative": "Conservative pruning with minimal quality loss (<5%). Suitable for high-end systems.",
        "moderate": "Moderate pruning with balanced quality and memory reduction (<10% quality loss).",
        "aggressive": "Aggressive pruning with significant memory reduction (<15% quality loss).",
        "extreme": "Extreme pruning for very constrained systems (<25% quality loss).",
        "structured_only": "Only structured pruning (layers and heads), no weight pruning.",
        "unstructured_only": "Only unstructured pruning (weights), no layer/head removal.",
        "progressive": "Progressive pruning with gradual reduction and quality monitoring.",
        "gpu_4gb": "Optimized for 4GB GPU memory systems.",
        "gpu_8gb": "Optimized for 8GB GPU memory systems.",
        "gpu_16gb": "Optimized for 16GB+ GPU memory systems."
    }


def get_preset_recommendations() -> Dict[str, Dict[str, Any]]:
    """Get recommendations for when to use each preset."""
    return {
        "conservative": {
            "gpu_memory": "16GB+",
            "use_case": "Production environments where quality is critical",
            "quality_priority": "High",
            "memory_priority": "Low"
        },
        "moderate": {
            "gpu_memory": "8-16GB",
            "use_case": "Balanced quality and memory requirements",
            "quality_priority": "Medium",
            "memory_priority": "Medium"
        },
        "aggressive": {
            "gpu_memory": "4-8GB",
            "use_case": "Development and testing with memory constraints",
            "quality_priority": "Medium",
            "memory_priority": "High"
        },
        "extreme": {
            "gpu_memory": "<4GB",
            "use_case": "Very constrained systems, proof of concept",
            "quality_priority": "Low",
            "memory_priority": "Very High"
        },
        "structured_only": {
            "gpu_memory": "Any",
            "use_case": "When you want to preserve model architecture",
            "quality_priority": "Medium",
            "memory_priority": "Medium"
        },
        "unstructured_only": {
            "gpu_memory": "Any",
            "use_case": "When you want to keep all layers and heads",
            "quality_priority": "Medium",
            "memory_priority": "Medium"
        },
        "progressive": {
            "gpu_memory": "Any",
            "use_case": "When you want to find optimal pruning level",
            "quality_priority": "High",
            "memory_priority": "Medium"
        },
        "gpu_4gb": {
            "gpu_memory": "4GB",
            "use_case": "Specific optimization for 4GB GPU systems",
            "quality_priority": "Low",
            "memory_priority": "Very High"
        },
        "gpu_8gb": {
            "gpu_memory": "8GB",
            "use_case": "Specific optimization for 8GB GPU systems",
            "quality_priority": "Medium",
            "memory_priority": "High"
        },
        "gpu_16gb": {
            "gpu_memory": "16GB+",
            "use_case": "Specific optimization for 16GB+ GPU systems",
            "quality_priority": "High",
            "memory_priority": "Medium"
        }
    }
