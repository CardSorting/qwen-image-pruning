#!/usr/bin/env python3
"""
Main entry point for the Qwen-Image pruning system.
This script should be run from the qwen_pruning directory.
"""

import argparse
import os
import sys
from typing import Optional

# Add the parent directory to Python path to access the qwen_pruning package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from the qwen_pruning package
from qwen_pruning.main.pruner import QwenModelPruner
from qwen_pruning.config.presets import create_pruning_presets, get_preset_descriptions
from qwen_pruning.core.types import PruningConfig, PruningStrategy, PruningMethod
from qwen_pruning.utils.memory_utils import MemoryUtils


def main():
    """Main entry point for the pruning system."""
    parser = argparse.ArgumentParser(
        description="Qwen-Image Model Pruning System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic pruning with preset
  python run_pruning.py --model_path ../Qwen-Image --preset aggressive

  # Custom pruning configuration
  python run_pruning.py --model_path ../Qwen-Image --text_encoder_sparsity 0.3 --transformer_sparsity 0.4

  # Target memory optimization
  python run_pruning.py --model_path ../Qwen-Image --target_memory 4.0

  # Analyze model only
  python run_pruning.py --model_path ../Qwen-Image --analyze_only

  # List available presets
  python run_pruning.py --list_presets
        """
    )
    
    # Model and output options
    parser.add_argument("--model_path", default="../Qwen-Image", 
                       help="Path to Qwen-Image model")
    parser.add_argument("--output_path", default="../Qwen-Image-pruned", 
                       help="Output path for pruned model")
    
    # Pruning strategy options
    parser.add_argument("--preset", choices=list(create_pruning_presets().keys()),
                       help="Use a predefined pruning preset")
    parser.add_argument("--strategy", choices=["structured", "unstructured", "hybrid", "progressive"],
                       default="hybrid", help="Pruning strategy")
    parser.add_argument("--method", choices=["magnitude", "gradient", "activation", "taylor", "snip", "grasp"],
                       default="magnitude", help="Pruning method")
    
    # Structured pruning options
    parser.add_argument("--text_encoder_layers", type=int, nargs="+",
                       help="Text encoder layers to remove (indices)")
    parser.add_argument("--transformer_layers", type=int, nargs="+",
                       help="Transformer layers to remove (indices)")
    parser.add_argument("--attention_heads", type=str,
                       help="Attention heads to remove (format: 'layer_idx:head1,head2;layer_idx:head3,head4')")
    
    # Unstructured pruning options
    parser.add_argument("--text_encoder_sparsity", type=float, default=0.0,
                       help="Text encoder sparsity (0.0-1.0)")
    parser.add_argument("--transformer_sparsity", type=float, default=0.0,
                       help="Transformer sparsity (0.0-1.0)")
    parser.add_argument("--vae_sparsity", type=float, default=0.0,
                       help="VAE sparsity (0.0-1.0)")
    
    # Progressive pruning options
    parser.add_argument("--progressive_steps", type=int, default=5,
                       help="Number of progressive pruning steps")
    parser.add_argument("--evaluation_interval", type=int, default=1,
                       help="Evaluation interval for progressive pruning")
    
    # Memory and quality options
    parser.add_argument("--target_memory", type=float,
                       help="Target memory usage in GB")
    parser.add_argument("--max_quality_loss", type=float, default=0.15,
                       help="Maximum acceptable quality loss (0.0-1.0)")
    
    # Analysis and utility options
    parser.add_argument("--analyze_only", action="store_true",
                       help="Only analyze the model, don't prune")
    parser.add_argument("--list_presets", action="store_true",
                       help="List available pruning presets")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Handle special commands
    if args.list_presets:
        list_presets()
        return
    
    # Validate model path
    if not os.path.exists(args.model_path):
        print(f"Error: Model path '{args.model_path}' does not exist")
        return 1
    
    # Initialize memory utils
    memory_utils = MemoryUtils()
    memory_utils.print_memory_usage("Initial")
    
    try:
        # Initialize pruner
        pruner = QwenModelPruner(args.model_path)
        
        if args.analyze_only:
            # Only analyze the model
            print("Analyzing model structure...")
            analysis = pruner.analyze_model()
            print_analysis_results(analysis)
            return 0
        
        # Create pruning configuration
        config = create_pruning_config(args)
        
        # Print configuration
        print_pruning_config(config)
        
        # Perform pruning
        print("Starting model pruning...")
        result = pruner.prune_model(config, args.output_path)
        
        # Print results
        pruner.print_pruning_statistics(result)
        
        if result.success:
            print(f"\n✅ Pruning completed successfully!")
            print(f"Pruned model saved to: {args.output_path}")
        else:
            print(f"\n❌ Pruning failed: {result.error_message}")
            return 1
        
        # Print final memory usage
        memory_utils.print_memory_usage("Final")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


def create_pruning_config(args) -> PruningConfig:
    """Create pruning configuration from command line arguments."""
    # Start with preset if provided
    if args.preset:
        presets = create_pruning_presets()
        config = presets[args.preset]
    else:
        # Create custom configuration
        config = PruningConfig()
    
    # Override with command line arguments
    config.strategy = PruningStrategy(args.strategy)
    config.method = PruningMethod(args.method)
    
    # Structured pruning options
    if args.text_encoder_layers:
        config.text_encoder_layers_to_remove = args.text_encoder_layers
    if args.transformer_layers:
        config.transformer_layers_to_remove = args.transformer_layers
    if args.attention_heads:
        config.attention_heads_to_remove = parse_attention_heads(args.attention_heads)
    
    # Unstructured pruning options
    if args.text_encoder_sparsity > 0:
        config.text_encoder_sparsity = args.text_encoder_sparsity
    if args.transformer_sparsity > 0:
        config.transformer_sparsity = args.transformer_sparsity
    if args.vae_sparsity > 0:
        config.vae_sparsity = args.vae_sparsity
    
    # Progressive pruning options
    config.progressive_steps = args.progressive_steps
    config.evaluation_interval = args.evaluation_interval
    
    # Memory and quality options
    if args.target_memory:
        config.target_memory_gb = args.target_memory
    config.max_quality_loss = args.max_quality_loss
    
    return config


def parse_attention_heads(heads_str: str) -> dict:
    """Parse attention heads string into dictionary."""
    heads_dict = {}
    
    # Format: "layer_idx:head1,head2;layer_idx:head3,head4"
    for layer_spec in heads_str.split(';'):
        if ':' in layer_spec:
            layer_idx, heads = layer_spec.split(':', 1)
            layer_idx = int(layer_idx)
            heads_list = [int(h) for h in heads.split(',')]
            heads_dict[layer_idx] = heads_list
    
    return heads_dict


def print_pruning_config(config: PruningConfig):
    """Print the pruning configuration."""
    print("\n" + "="*50)
    print("PRUNING CONFIGURATION")
    print("="*50)
    print(f"Strategy: {config.strategy.value}")
    print(f"Method: {config.method.value}")
    
    if config.text_encoder_layers_to_remove:
        print(f"Text encoder layers to remove: {config.text_encoder_layers_to_remove}")
    if config.transformer_layers_to_remove:
        print(f"Transformer layers to remove: {config.transformer_layers_to_remove}")
    if config.attention_heads_to_remove:
        print(f"Attention heads to remove: {config.attention_heads_to_remove}")
    
    print(f"Text encoder sparsity: {config.text_encoder_sparsity*100:.1f}%")
    print(f"Transformer sparsity: {config.transformer_sparsity*100:.1f}%")
    print(f"VAE sparsity: {config.vae_sparsity*100:.1f}%")
    
    if config.target_memory_gb:
        print(f"Target memory: {config.target_memory_gb:.1f} GB")
    print(f"Max quality loss: {config.max_quality_loss*100:.1f}%")
    print("="*50)


def print_analysis_results(analysis):
    """Print model analysis results."""
    print("\n" + "="*50)
    print("MODEL ANALYSIS RESULTS")
    print("="*50)
    
    print(f"Total parameters: {analysis.total_parameters:,} ({analysis.total_parameters/1e9:.2f}B)")
    
    print(f"\nMemory usage:")
    for component, memory in analysis.memory_usage.items():
        print(f"  {component}: {memory:.2f} GB")
    
    print(f"\nText encoder:")
    print(f"  Layers: {analysis.text_encoder['num_layers']}")
    print(f"  Hidden size: {analysis.text_encoder['hidden_size']}")
    print(f"  Attention heads: {analysis.text_encoder['num_attention_heads']}")
    
    print(f"\nTransformer:")
    print(f"  Layers: {analysis.transformer['num_layers']}")
    print(f"  Attention heads: {analysis.transformer['num_attention_heads']}")
    print(f"  Head dimension: {analysis.transformer['attention_head_dim']}")
    
    print(f"\nVAE:")
    print(f"  Parameters: {analysis.vae['num_parameters']:,}")
    print(f"  Latent dim: {analysis.vae['latent_dim']}")
    
    print("="*50)


def list_presets():
    """List available pruning presets."""
    presets = create_pruning_presets()
    descriptions = get_preset_descriptions()
    
    print("\nAvailable Pruning Presets:")
    print("="*50)
    
    for name, config in presets.items():
        description = descriptions.get(name, "No description available")
        print(f"\n{name.upper()}:")
        print(f"  Description: {description}")
        print(f"  Strategy: {config.strategy.value}")
        print(f"  Target memory: {config.target_memory_gb:.1f} GB")
        print(f"  Max quality loss: {config.max_quality_loss*100:.1f}%")
        print(f"  Text encoder sparsity: {config.text_encoder_sparsity*100:.1f}%")
        print(f"  Transformer sparsity: {config.transformer_sparsity*100:.1f}%")
        print(f"  VAE sparsity: {config.vae_sparsity*100:.1f}%")
    
    print("="*50)


if __name__ == "__main__":
    sys.exit(main())
