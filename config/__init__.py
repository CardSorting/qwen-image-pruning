"""
Configuration module for Qwen-Image pruning system.
Contains configuration management and preset configurations.
"""

from .config_manager import ConfigManager
from .presets import create_pruning_presets, get_preset_config, get_preset_descriptions

__all__ = [
    "ConfigManager",
    "create_pruning_presets",
    "get_preset_config",
    "get_preset_descriptions"
]
