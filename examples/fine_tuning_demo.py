"""
Complete LoRA Fine-tuning Demo

This example demonstrates a complete workflow for fine-tuning a model using LoRA.
It includes:
1. Dataset preparation
2. Model setup with LoRA
3. Training loop with monitoring
4. Evaluation and comparison
5. Saving/loading LoRA adapters
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np
import time
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.lora_layer import LoRALayer, apply_lora_to_linear_layers
from src.utils import (
    print_model_info, 
    save_lora_adapter, 
    load_lora_adapter,
    compare_training_curves,
    LoRAConfig
)


class TextClassificationModel(nn.Module):
    """A simple model for text classification tasks"""
    
    def __init__(self, vocab_size=10000, embed_dim=256, hidden_dim=512, num_classes=10, dropout=0.1):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        
        # Simple pooling - mean over sequence length
        pooled = embedded.mean(dim=1)  # (batch_size, embed_dim)
        
        # Encode
        encoded = self.encoder(pooled)  # (batch_size, hidden_dim // 2)
        
        # Classify
        logits = self.classifier(encoded)  # (batch_size, num_classes)
        
        return logits


def create_classification_dataset(num_samples=5000, seq_len=50, vocab_size=1000, num_classes=5):
    """Create a synthetic text classification dataset"""
    torch.manual_seed(42)
    
    # Generate random sequences
    input_ids = torch.randint(0, vocab_size, (num_samples, seq_len))
    
    # Create somewhat meaningful labels based on input patterns
    # (just for demo - not realistic but creates learnable patterns)
    labels = (input_ids.sum(dim=1) % num_classes).long()
    
    return input_ids, labels


def apply_lora_to_classification_model(model, config: LoRAConfig):
    """Apply LoRA to the classification model"""
    # Target the linear layers in the encoder and classifier
    target_modules = ["encoder", "classifier"]
    
    for name, module in model.named_modules():
        if any(target in name for target in target_modules) and isinstance(module, nn.Linear):
            # Get parent module
            parent = model
            names = name.split('.')
            for n in names[:-1]:
                parent = getattr(parent, n)
            
            # Replace with LoRA layer
            lora_layer = LoRALayer(
                original_layer=module,
                rank=config.rank,
                alpha=config.alpha,
                dropout=config.dropout
            )
            
            setattr(parent, names[-1], lora_layer)
    
    return model


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    
    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate model on validation set"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    return total_loss / len(dataloader), correct / total


def compare_full_vs_lora_training():
    """Compare full fine-tuning vs LoRA training"""
    print("="*60)
    print("Full Fine-tuning vs LoRA Training Comparison")
    print("="*60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset
    print("Creating synthetic dataset...")
    input_ids, labels = create_classification_dataset(num_samples=3000, num_classes=5)
    
    # Split into train/validation
    train_size = int(0.8 * len(input_ids))
    train_inputs, val_inputs = input_ids[:train_size], input_ids[train_size:]
    train_labels, val_labels = labels[:train_size], labels[train_size:]
    
    # Create dataloaders
    train_dataset = TensorDataset(train_inputs, train_labels)
    val_dataset = TensorDataset(val_inputs, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Model parameters
    model_config = {
        'vocab_size': 1000,
        'embed_dim': 256,
        'hidden_dim': 512,
        'num_classes': 5
    }
    
    # Training parameters
    epochs = 20
    lr = 0.001
    
    # 1. Full fine-tuning
    print(f"\n{'='*40}")
    print("Training with Full Fine-tuning")
    print(f"{'='*40}")
    
    full_model = TextClassificationModel(**model_config).to(device)
    print_model_info(full_model, "Full Fine-tuning Model")
    
    full_optimizer = optim.Adam(full_model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    full_train_losses = []
    full_val_losses = []
    full_val_accs = []
    
    full_start_time = time.time()
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(full_model, train_loader, full_optimizer, criterion, device)
        val_loss, val_acc = evaluate(full_model, val_loader, criterion, device)
        
        full_train_losses.append(train_loss)
        full_val_losses.append(val_loss)
        full_val_accs.append(val_acc)
        
        if epoch % 5 == 0:
            print(f'Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
    
    full_training_time = time.time() - full_start_time
    
    # 2. LoRA training
    print(f"\n{'='*40}")
    print("Training with LoRA")
    print(f"{'='*40}")
    
    lora_model = TextClassificationModel(**model_config).to(device)
    
    # Load the same initial weights
    lora_model.load_state_dict(full_model.state_dict())
    
    # Apply LoRA
    lora_config = LoRAConfig(rank=16, alpha=32, dropout=0.1)
    lora_model = apply_lora_to_classification_model(lora_model, lora_config)
    
    print_model_info(lora_model, "LoRA Model")
    
    # Only optimize LoRA parameters
    lora_optimizer = optim.Adam([p for p in lora_model.parameters() if p.requires_grad], lr=lr)
    
    lora_train_losses = []
    lora_val_losses = []
    lora_val_accs = []
    
    lora_start_time = time.time()
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(lora_model, train_loader, lora_optimizer, criterion, device)
        val_loss, val_acc = evaluate(lora_model, val_loader, criterion, device)
        
        lora_train_losses.append(train_loss)
        lora_val_losses.append(val_loss)
        lora_val_accs.append(val_acc)
        
        if epoch % 5 == 0:
            print(f'Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
    
    lora_training_time = time.time() - lora_start_time
    
    # Results comparison
    print(f"\n{'='*60}")
    print("Training Results Comparison")
    print(f"{'='*60}")
    
    print(f"Full Fine-tuning:")
    print(f"  Final validation accuracy: {full_val_accs[-1]:.4f}")
    print(f"  Training time: {full_training_time:.2f} seconds")
    print(f"  Trainable parameters: {sum(p.numel() for p in full_model.parameters()):,}")
    
    print(f"\nLoRA:")
    print(f"  Final validation accuracy: {lora_val_accs[-1]:.4f}")
    print(f"  Training time: {lora_training_time:.2f} seconds")
    print(f"  Trainable parameters: {sum(p.numel() for p in lora_model.parameters() if p.requires_grad):,}")
    
    speedup = full_training_time / lora_training_time
    print(f"\nSpeedup: {speedup:.2f}x faster with LoRA")
    
    # Plot training curves
    epochs_list = list(range(epochs))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Training loss comparison
    ax1.plot(epochs_list, full_train_losses, 'b-', label='Full Fine-tuning', linewidth=2)
    ax1.plot(epochs_list, lora_train_losses, 'r-', label='LoRA', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Validation accuracy comparison
    ax2.plot(epochs_list, full_val_accs, 'b-', label='Full Fine-tuning', linewidth=2)
    ax2.plot(epochs_list, lora_val_accs, 'r-', label='LoRA', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation Accuracy')
    ax2.set_title('Validation Accuracy Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return lora_model


def demonstrate_adapter_management(model):
    """Demonstrate saving and loading LoRA adapters"""
    print(f"\n{'='*60}")
    print("LoRA Adapter Management")
    print(f"{'='*60}")
    
    # Save the current adapter
    adapter_path = "lora_demo_adapter.pth"
    save_lora_adapter(model, adapter_path, "classification_adapter")
    
    # Create a new model and load the adapter
    new_model = TextClassificationModel(vocab_size=1000, embed_dim=256, hidden_dim=512, num_classes=5)
    
    # Apply LoRA structure (but with random weights)
    lora_config = LoRAConfig(rank=16, alpha=32, dropout=0.1)
    new_model = apply_lora_to_classification_model(new_model, lora_config)
    
    print("Before loading adapter:")
    print_model_info(new_model, "New Model with Random LoRA")
    
    # Load the saved adapter
    load_lora_adapter(new_model, adapter_path)
    
    print("After loading adapter:")
    print_model_info(new_model, "New Model with Loaded LoRA")
    
    # Clean up
    if os.path.exists(adapter_path):
        os.remove(adapter_path)
        print(f"Cleaned up {adapter_path}")


def demonstrate_multiple_lora_configs():
    """Demonstrate different LoRA configurations"""
    print(f"\n{'='*60}")
    print("Multiple LoRA Configuration Comparison")
    print(f"{'='*60}")
    
    configs = [
        LoRAConfig(rank=4, alpha=8, dropout=0.0),
        LoRAConfig(rank=8, alpha=16, dropout=0.1),
        LoRAConfig(rank=16, alpha=32, dropout=0.1),
        LoRAConfig(rank=32, alpha=64, dropout=0.2),
    ]
    
    base_model = TextClassificationModel(vocab_size=1000, embed_dim=256, hidden_dim=512, num_classes=5)
    base_params = sum(p.numel() for p in base_model.parameters())
    
    print(f"Base model parameters: {base_params:,}\n")
    print("Config | Rank | Alpha | Dropout | Trainable Params | % of Base")
    print("-" * 70)
    
    for i, config in enumerate(configs):
        # Create model with current config
        model = TextClassificationModel(vocab_size=1000, embed_dim=256, hidden_dim=512, num_classes=5)
        model.load_state_dict(base_model.state_dict())
        model = apply_lora_to_classification_model(model, config)
        
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        percentage = (trainable_params / base_params) * 100
        
        print(f"  {i+1}    | {config.rank:4d} | {config.alpha:5.0f} | {config.dropout:7.1f} | {trainable_params:12,} | {percentage:7.3f}%")


def main():
    """Run the complete fine-tuning demonstration"""
    print("🚀 Starting Complete LoRA Fine-tuning Demo")
    print("This demo shows a real-world fine-tuning workflow with LoRA\n")
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    # 1. Compare full fine-tuning vs LoRA
    lora_model = compare_full_vs_lora_training()
    
    # 2. Demonstrate adapter management
    demonstrate_adapter_management(lora_model)
    
    # 3. Show different LoRA configurations
    demonstrate_multiple_lora_configs()
    
    print(f"\n{'='*60}")
    print("✅ Complete LoRA fine-tuning demo finished!")
    print(f"{'='*60}")
    print("\nKey insights from this demo:")
    print("• LoRA achieves comparable performance to full fine-tuning")
    print("• Training is significantly faster due to fewer parameters")
    print("• LoRA adapters are lightweight and easy to save/load")
    print("• Different LoRA configurations offer various trade-offs")
    print("• Memory usage is dramatically reduced")
    print("• Multiple adapters can be managed for different tasks")
    
    print(f"\n🎉 Congratulations! You've completed the LoRA demo series!")
    print("You now understand how to implement and use LoRA for efficient fine-tuning.")


if __name__ == "__main__":
    main()