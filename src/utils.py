"""
Utility functions for LoRA demo
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Dict, Any


def visualize_weight_updates(
    original_weights: torch.Tensor,
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    scaling: float = 1.0,
    title: str = "LoRA Weight Updates"
) -> None:
    """
    Visualize the weight updates from LoRA adaptation
    
    Args:
        original_weights: Original weight matrix
        lora_A: LoRA A matrix (rank x in_features)
        lora_B: LoRA B matrix (out_features x rank)
        scaling: LoRA scaling factor
        title: Plot title
    """
    # Calculate LoRA update
    lora_update = (lora_B @ lora_A) * scaling
    
    # Convert to numpy for plotting
    original = original_weights.detach().cpu().numpy()
    update = lora_update.detach().cpu().numpy()
    updated = original + update
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original weights
    im1 = axes[0].imshow(original, cmap='RdBu', aspect='auto')
    axes[0].set_title('Original Weights')
    axes[0].set_xlabel('Input Features')
    axes[0].set_ylabel('Output Features')
    plt.colorbar(im1, ax=axes[0])
    
    # LoRA update
    im2 = axes[1].imshow(update, cmap='RdBu', aspect='auto')
    axes[1].set_title('LoRA Update (BA)')
    axes[1].set_xlabel('Input Features')
    axes[1].set_ylabel('Output Features')
    plt.colorbar(im2, ax=axes[1])
    
    # Updated weights
    im3 = axes[2].imshow(updated, cmap='RdBu', aspect='auto')
    axes[2].set_title('Updated Weights (W + BA)')
    axes[2].set_xlabel('Input Features')
    axes[2].set_ylabel('Output Features')
    plt.colorbar(im3, ax=axes[2])
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_rank_analysis(
    ranks: List[int],
    performance_scores: List[float],
    parameter_counts: List[int],
    title: str = "LoRA Rank Analysis"
) -> None:
    """
    Plot the relationship between LoRA rank, performance, and parameter count
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Performance vs Rank
    ax1.plot(ranks, performance_scores, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('LoRA Rank')
    ax1.set_ylabel('Performance Score')
    ax1.set_title('Performance vs LoRA Rank')
    ax1.grid(True, alpha=0.3)
    
    # Parameter Count vs Rank
    ax2.plot(ranks, parameter_counts, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('LoRA Rank')
    ax2.set_ylabel('Trainable Parameters')
    ax2.set_title('Parameter Count vs LoRA Rank')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def compare_training_curves(
    full_finetuning_losses: List[float],
    lora_losses: List[float],
    epochs: List[int],
    title: str = "Training Comparison"
) -> None:
    """
    Compare training curves between full fine-tuning and LoRA
    """
    plt.figure(figsize=(10, 6))
    
    plt.plot(epochs, full_finetuning_losses, 'b-', label='Full Fine-tuning', linewidth=2)
    plt.plot(epochs, lora_losses, 'r-', label='LoRA', linewidth=2)
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def print_model_info(model: nn.Module, model_name: str = "Model") -> None:
    """
    Print detailed information about a model's parameters
    """
    from src.lora_layer import count_lora_parameters
    
    trainable, total, percentage = count_lora_parameters(model)
    
    print(f"\n{'='*50}")
    print(f"{model_name} Information")
    print(f"{'='*50}")
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Percentage trainable: {percentage:.4f}%")
    print(f"Memory reduction: {100 - percentage:.4f}%")
    
    # Count LoRA layers
    lora_layers = sum(1 for module in model.modules() 
                     if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'))
    print(f"LoRA layers: {lora_layers}")
    print(f"{'='*50}\n")


def create_synthetic_data(
    num_samples: int = 1000,
    input_dim: int = 128,
    output_dim: int = 64,
    noise_level: float = 0.1
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create synthetic data for testing LoRA
    
    Returns:
        (X, y) where X is input data and y is target data
    """
    torch.manual_seed(42)
    
    # Generate random input
    X = torch.randn(num_samples, input_dim)
    
    # Create a ground truth transformation matrix
    W_true = torch.randn(output_dim, input_dim) * 0.1
    
    # Generate targets with some noise
    y = X @ W_true.T + torch.randn(num_samples, output_dim) * noise_level
    
    return X, y


def save_lora_adapter(
    model: nn.Module,
    save_path: str,
    adapter_name: str = "lora_adapter"
) -> None:
    """
    Save only the LoRA adapter weights (not the full model)
    """
    lora_state_dict = {}
    
    for name, module in model.named_modules():
        if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
            lora_state_dict[f"{name}.lora_A"] = module.lora_A
            lora_state_dict[f"{name}.lora_B"] = module.lora_B
            
    torch.save({
        'adapter_name': adapter_name,
        'lora_state_dict': lora_state_dict
    }, save_path)
    
    print(f"LoRA adapter saved to {save_path}")


def load_lora_adapter(
    model: nn.Module,
    load_path: str
) -> None:
    """
    Load LoRA adapter weights into a model
    """
    checkpoint = torch.load(load_path)
    lora_state_dict = checkpoint['lora_state_dict']
    
    for name, module in model.named_modules():
        if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
            if f"{name}.lora_A" in lora_state_dict:
                module.lora_A.data = lora_state_dict[f"{name}.lora_A"]
            if f"{name}.lora_B" in lora_state_dict:
                module.lora_B.data = lora_state_dict[f"{name}.lora_B"]
                
    print(f"LoRA adapter loaded from {load_path}")


class LoRAConfig:
    """Configuration class for LoRA parameters"""
    
    def __init__(
        self,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        target_modules: List[str] = None,
        merge_weights: bool = False
    ):
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self.target_modules = target_modules or ["q_proj", "v_proj", "k_proj", "o_proj"]
        self.merge_weights = merge_weights
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'rank': self.rank,
            'alpha': self.alpha,
            'dropout': self.dropout,
            'target_modules': self.target_modules,
            'merge_weights': self.merge_weights
        }