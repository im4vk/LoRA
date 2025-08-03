"""
LoRA Demo Package

A comprehensive implementation of Low-Rank Adaptation for efficient neural network fine-tuning.
"""

from .lora_layer import LoRALayer, MultiLoRALayer, apply_lora_to_linear_layers, count_lora_parameters
from .utils import LoRAConfig, visualize_weight_updates, print_model_info, create_synthetic_data

__version__ = "1.0.0"
__all__ = [
    "LoRALayer",
    "MultiLoRALayer", 
    "apply_lora_to_linear_layers",
    "count_lora_parameters",
    "LoRAConfig",
    "visualize_weight_updates",
    "print_model_info",
    "create_synthetic_data"
]