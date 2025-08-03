"""
Basic LoRA Example

This example demonstrates the fundamental concepts of LoRA on a simple neural network.
It shows how to:
1. Create a basic model with linear layers
2. Apply LoRA adaptation
3. Train the model and visualize the results
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.lora_layer import LoRALayer, count_lora_parameters
from src.utils import (
    print_model_info, 
    create_synthetic_data, 
    visualize_weight_updates,
    compare_training_curves
)


class SimpleNet(nn.Module):
    """A simple neural network for demonstration"""
    
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x):
        return self.layers(x)


class SimpleNetWithLoRA(nn.Module):
    """Same network but with LoRA adapters"""
    
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=64, lora_rank=16, lora_alpha=32):
        super().__init__()
        
        # Create the base layers
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, output_dim)
        
        # Apply LoRA to specific layers
        self.lora_layer1 = LoRALayer(self.layer1, rank=lora_rank, alpha=lora_alpha)
        self.lora_layer2 = LoRALayer(self.layer2, rank=lora_rank, alpha=lora_alpha)
        self.lora_layer3 = LoRALayer(self.layer3, rank=lora_rank, alpha=lora_alpha)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.lora_layer1(x))
        x = self.relu(self.lora_layer2(x))
        x = self.lora_layer3(x)
        return x


def train_model(model, train_data, train_targets, epochs=100, lr=0.001):
    """Train a model and return training losses"""
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    criterion = nn.MSELoss()
    
    losses = []
    model.train()
    
    print(f"Training for {epochs} epochs...")
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(train_data)
        loss = criterion(outputs, train_targets)
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}')
    
    return losses


def demonstrate_lora_efficiency():
    """Demonstrate the parameter efficiency of LoRA"""
    print("="*60)
    print("LoRA Parameter Efficiency Demonstration")
    print("="*60)
    
    # Create models
    full_model = SimpleNet(input_dim=128, hidden_dim=256, output_dim=64)
    lora_model = SimpleNetWithLoRA(input_dim=128, hidden_dim=256, output_dim=64, 
                                   lora_rank=16, lora_alpha=32)
    
    # Print model information
    print_model_info(full_model, "Full Fine-tuning Model")
    print_model_info(lora_model, "LoRA Model")
    
    # Calculate parameter reduction
    full_params = sum(p.numel() for p in full_model.parameters())
    lora_trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    
    reduction_factor = full_params / lora_trainable_params
    print(f"Parameter reduction factor: {reduction_factor:.1f}x")
    print(f"Memory savings: {(1 - lora_trainable_params/full_params) * 100:.2f}%")


def demonstrate_rank_sensitivity():
    """Show how different ranks affect the model"""
    print("\n" + "="*60)
    print("LoRA Rank Sensitivity Analysis")
    print("="*60)
    
    ranks = [1, 2, 4, 8, 16, 32, 64]
    
    # Generate synthetic data
    X, y = create_synthetic_data(num_samples=500, input_dim=128, output_dim=64)
    
    results = []
    
    for rank in ranks:
        print(f"\nTesting rank {rank}...")
        
        # Create model with current rank
        model = SimpleNetWithLoRA(lora_rank=rank, lora_alpha=32)
        
        # Count parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Train briefly
        losses = train_model(model, X, y, epochs=50, lr=0.01)
        final_loss = losses[-1]
        
        results.append({
            'rank': rank,
            'trainable_params': trainable_params,
            'final_loss': final_loss
        })
        
        print(f"Rank {rank}: {trainable_params} params, final loss: {final_loss:.6f}")
    
    # Plot results
    ranks = [r['rank'] for r in results]
    params = [r['trainable_params'] for r in results]
    losses = [r['final_loss'] for r in results]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(ranks, losses, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('LoRA Rank')
    ax1.set_ylabel('Final Training Loss')
    ax1.set_title('Performance vs Rank')
    ax1.set_xscale('log', base=2)
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(ranks, params, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('LoRA Rank')
    ax2.set_ylabel('Trainable Parameters')
    ax2.set_title('Parameter Count vs Rank')
    ax2.set_xscale('log', base=2)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def demonstrate_weight_visualization():
    """Visualize how LoRA updates the weights"""
    print("\n" + "="*60)
    print("LoRA Weight Update Visualization")
    print("="*60)
    
    # Create a simple linear layer and LoRA adapter
    linear_layer = nn.Linear(64, 32)
    lora_layer = LoRALayer(linear_layer, rank=8, alpha=16)
    
    # Initialize with some random updates
    with torch.no_grad():
        lora_layer.lora_A.normal_(0, 0.1)
        lora_layer.lora_B.normal_(0, 0.1)
    
    # Visualize the weight updates
    visualize_weight_updates(
        original_weights=linear_layer.weight,
        lora_A=lora_layer.lora_A,
        lora_B=lora_layer.lora_B,
        scaling=lora_layer.scaling,
        title="LoRA Weight Updates (Rank=8)"
    )


def main():
    """Run the complete basic LoRA demonstration"""
    print("🚀 Starting Basic LoRA Demonstration")
    print("This demo will show you the fundamental concepts of LoRA\n")
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    # 1. Demonstrate parameter efficiency
    demonstrate_lora_efficiency()
    
    # 2. Show rank sensitivity
    demonstrate_rank_sensitivity()
    
    # 3. Visualize weight updates
    demonstrate_weight_visualization()
    
    print("\n" + "="*60)
    print("✅ Basic LoRA demonstration completed!")
    print("="*60)
    print("\nKey takeaways:")
    print("• LoRA dramatically reduces trainable parameters (10-1000x reduction)")
    print("• Higher ranks generally improve performance but increase parameters")
    print("• LoRA updates are additive to original weights")
    print("• The technique is very memory and compute efficient")
    print("\nNext: Try the transformer example for more advanced usage!")


if __name__ == "__main__":
    main()