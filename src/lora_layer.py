"""
LoRA (Low-Rank Adaptation) Layer Implementation

This module provides a complete implementation of LoRA for PyTorch neural networks.
LoRA enables efficient fine-tuning by introducing low-rank decomposition matrices.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Union


class LoRALayer(nn.Module):
    """
    LoRA (Low-Rank Adaptation) Layer
    
    Wraps an existing linear layer and adds low-rank adaptation matrices.
    The original weights are frozen, and only the LoRA parameters are trained.
    
    Args:
        original_layer: The original nn.Linear layer to adapt
        rank: The rank of the low-rank decomposition (r in the paper)
        alpha: Scaling parameter for the LoRA output
        dropout: Dropout probability for LoRA path
        merge_weights: Whether to merge LoRA weights into original weights
    """
    
    def __init__(
        self,
        original_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        merge_weights: bool = False
    ):
        super().__init__()
        
        # Store original layer (frozen)
        self.original_layer = original_layer
        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        
        # LoRA parameters
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.merge_weights = merge_weights
        
        # Freeze original weights
        for param in self.original_layer.parameters():
            param.requires_grad = False
            
        # LoRA matrices: W + BA where B is (out_features, rank) and A is (rank, in_features)
        self.lora_A = nn.Parameter(torch.zeros(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        
        # Dropout for LoRA path
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        
        # Initialize LoRA weights
        self.reset_parameters()
        
        # Track if weights are merged
        self.merged = False
        
    def reset_parameters(self):
        """Initialize LoRA parameters using Kaiming uniform for A and zeros for B"""
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        
    def merge(self):
        """Merge LoRA weights into the original layer weights"""
        if not self.merged:
            # W' = W + BA
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.original_layer.weight.data += delta_w
            self.merged = True
            
    def unmerge(self):
        """Separate LoRA weights from the original layer weights"""
        if self.merged:
            # W = W' - BA
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.original_layer.weight.data -= delta_w
            self.merged = False
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through LoRA layer
        
        Args:
            x: Input tensor of shape (..., in_features)
            
        Returns:
            Output tensor of shape (..., out_features)
        """
        # Original layer output
        original_output = self.original_layer(x)
        
        if self.merged:
            # If weights are merged, just return original output
            return original_output
        else:
            # LoRA path: x -> A -> dropout -> B -> scale
            lora_output = self.dropout(x) @ self.lora_A.T  # (..., rank)
            lora_output = lora_output @ self.lora_B.T      # (..., out_features)
            lora_output = lora_output * self.scaling
            
            return original_output + lora_output
    
    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, rank={self.rank}, alpha={self.alpha}'


class MultiLoRALayer(nn.Module):
    """
    Multiple LoRA adaptations for the same layer
    
    Allows switching between different LoRA adaptations for different tasks.
    """
    
    def __init__(
        self,
        original_layer: nn.Linear,
        adapters: dict,
        active_adapter: Optional[str] = None
    ):
        super().__init__()
        
        self.original_layer = original_layer
        self.adapters = nn.ModuleDict()
        
        # Create LoRA layers for each adapter
        for name, config in adapters.items():
            self.adapters[name] = LoRALayer(
                original_layer=original_layer,
                **config
            )
            
        self.active_adapter = active_adapter
        
        # Freeze original weights
        for param in self.original_layer.parameters():
            param.requires_grad = False
            
    def set_active_adapter(self, adapter_name: str):
        """Set the active adapter"""
        if adapter_name not in self.adapters:
            raise ValueError(f"Adapter '{adapter_name}' not found")
        self.active_adapter = adapter_name
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.active_adapter is None:
            return self.original_layer(x)
        
        return self.adapters[self.active_adapter](x)


def apply_lora_to_linear_layers(
    model: nn.Module,
    target_modules: list,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0
) -> nn.Module:
    """
    Apply LoRA to specified linear layers in a model
    
    Args:
        model: PyTorch model to modify
        target_modules: List of module names to apply LoRA to
        rank: LoRA rank
        alpha: LoRA alpha parameter
        dropout: LoRA dropout rate
        
    Returns:
        Modified model with LoRA layers
    """
    for name, module in model.named_modules():
        if any(target in name for target in target_modules) and isinstance(module, nn.Linear):
            # Replace the linear layer with LoRA layer
            parent = model
            names = name.split('.')
            for n in names[:-1]:
                parent = getattr(parent, n)
            
            lora_layer = LoRALayer(
                original_layer=module,
                rank=rank,
                alpha=alpha,
                dropout=dropout
            )
            
            setattr(parent, names[-1], lora_layer)
    
    return model


def count_lora_parameters(model: nn.Module) -> tuple:
    """
    Count trainable and total parameters in a model with LoRA
    
    Returns:
        (trainable_params, total_params, trainable_percentage)
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    trainable_percentage = 100 * trainable_params / total_params
    
    return trainable_params, total_params, trainable_percentage