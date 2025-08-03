"""
Transformer LoRA Example

This example demonstrates LoRA application to transformer models, specifically
focusing on attention mechanisms which are the most common use case for LoRA.

Key concepts demonstrated:
1. Applying LoRA to attention layers (Q, K, V projections)
2. Multi-head attention with LoRA
3. Transformer block with selective LoRA application
4. Comparison with full fine-tuning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.lora_layer import LoRALayer, apply_lora_to_linear_layers, count_lora_parameters
from src.utils import print_model_info, create_synthetic_data


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""
    
    def __init__(self, d_model=512, num_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
    def forward(self, query, key, value, mask=None):
        batch_size, seq_len, d_model = query.size()
        
        # Linear transformations and split into heads
        Q = self.q_proj(query).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        
        # Final linear transformation
        output = self.o_proj(context)
        
        return output, attention_weights


class TransformerBlock(nn.Module):
    """A single transformer block with attention and feed-forward layers"""
    
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output, _ = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class SimpleTransformer(nn.Module):
    """A simple transformer model for demonstration"""
    
    def __init__(self, vocab_size=1000, d_model=512, num_heads=8, num_layers=6, 
                 d_ff=2048, max_length=512, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(max_length, d_model))
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        seq_len = x.size(1)
        
        # Embedding + positional encoding
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = x + self.pos_encoding[:seq_len, :]
        x = self.dropout(x)
        
        # Transformer blocks
        for block in self.transformer_blocks:
            x = block(x, mask)
            
        # Final layer norm and projection
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits


def apply_lora_to_transformer(
    model: SimpleTransformer,
    target_modules=None,
    rank=16,
    alpha=32,
    dropout=0.0
):
    """Apply LoRA to specific modules in the transformer"""
    if target_modules is None:
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]
    
    # Apply LoRA to attention layers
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
                rank=rank,
                alpha=alpha,
                dropout=dropout
            )
            
            setattr(parent, names[-1], lora_layer)
    
    return model


def create_sample_data(vocab_size=1000, seq_len=128, batch_size=32):
    """Create sample data for transformer training"""
    # Generate random token sequences
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # Create labels (next token prediction)
    labels = torch.roll(input_ids, -1, dims=1)
    labels[:, -1] = 0  # Padding token
    
    return input_ids, labels


def train_transformer_step(model, input_ids, labels, optimizer, criterion):
    """Single training step for transformer"""
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    logits = model(input_ids)
    
    # Reshape for loss calculation
    loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
    
    # Backward pass
    loss.backward()
    optimizer.step()
    
    return loss.item()


def demonstrate_transformer_lora():
    """Demonstrate LoRA application to transformer model"""
    print("="*60)
    print("Transformer LoRA Demonstration")
    print("="*60)
    
    # Model parameters
    vocab_size = 1000
    d_model = 256
    num_heads = 8
    num_layers = 4
    seq_len = 64
    batch_size = 16
    
    # Create base transformer
    base_model = SimpleTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers
    )
    
    print_model_info(base_model, "Base Transformer")
    
    # Apply LoRA to attention layers only
    lora_model = SimpleTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers
    )
    
    # Copy weights from base model
    lora_model.load_state_dict(base_model.state_dict())
    
    # Apply LoRA
    lora_model = apply_lora_to_transformer(
        lora_model,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        rank=16,
        alpha=32
    )
    
    print_model_info(lora_model, "Transformer with LoRA")
    
    # Compare parameter efficiency
    base_params = sum(p.numel() for p in base_model.parameters())
    lora_trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    
    print(f"\nParameter Efficiency:")
    print(f"Base model parameters: {base_params:,}")
    print(f"LoRA trainable parameters: {lora_trainable:,}")
    print(f"Reduction factor: {base_params / lora_trainable:.1f}x")
    print(f"LoRA overhead: {(lora_trainable / base_params) * 100:.3f}%")


def demonstrate_selective_lora_application():
    """Show how to apply LoRA to different components selectively"""
    print("\n" + "="*60)
    print("Selective LoRA Application")
    print("="*60)
    
    configs = [
        {
            "name": "Query + Key only",
            "modules": ["q_proj", "k_proj"],
            "rank": 16
        },
        {
            "name": "Query + Value only", 
            "modules": ["q_proj", "v_proj"],
            "rank": 16
        },
        {
            "name": "All attention projections",
            "modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "rank": 16
        },
        {
            "name": "Attention + Feed-forward",
            "modules": ["q_proj", "k_proj", "v_proj", "o_proj", "feed_forward"],
            "rank": 8
        }
    ]
    
    base_model = SimpleTransformer(d_model=256, num_heads=8, num_layers=2)
    base_params = sum(p.numel() for p in base_model.parameters())
    
    print(f"Base model parameters: {base_params:,}\n")
    
    for config in configs:
        # Create a copy of the model
        model = SimpleTransformer(d_model=256, num_heads=8, num_layers=2)
        model.load_state_dict(base_model.state_dict())
        
        # Apply LoRA with current configuration
        model = apply_lora_to_transformer(
            model,
            target_modules=config["modules"],
            rank=config["rank"],
            alpha=32
        )
        
        # Count parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        percentage = (trainable_params / base_params) * 100
        
        print(f"{config['name']}:")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Percentage of base: {percentage:.3f}%")
        print(f"  Reduction factor: {base_params / trainable_params:.1f}x")
        print()


def demonstrate_rank_comparison():
    """Compare different LoRA ranks on transformer"""
    print("="*60)
    print("LoRA Rank Comparison on Transformer")
    print("="*60)
    
    ranks = [1, 2, 4, 8, 16, 32, 64]
    
    # Base model
    base_model = SimpleTransformer(d_model=256, num_heads=8, num_layers=2)
    base_params = sum(p.numel() for p in base_model.parameters())
    
    print("Rank | Trainable Params | % of Base | Memory Saving")
    print("-" * 55)
    
    for rank in ranks:
        # Create model with current rank
        model = SimpleTransformer(d_model=256, num_heads=8, num_layers=2)
        model.load_state_dict(base_model.state_dict())
        
        model = apply_lora_to_transformer(
            model,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            rank=rank,
            alpha=32
        )
        
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        percentage = (trainable_params / base_params) * 100
        memory_saving = 100 - percentage
        
        print(f"{rank:4d} | {trainable_params:13,} | {percentage:7.3f}% | {memory_saving:11.2f}%")


def main():
    """Run the complete transformer LoRA demonstration"""
    print("🚀 Starting Transformer LoRA Demonstration")
    print("This demo shows advanced LoRA usage with transformer architectures\n")
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    # 1. Basic transformer LoRA application
    demonstrate_transformer_lora()
    
    # 2. Selective LoRA application strategies
    demonstrate_selective_lora_application()
    
    # 3. Rank comparison analysis
    demonstrate_rank_comparison()
    
    print("\n" + "="*60)
    print("✅ Transformer LoRA demonstration completed!")
    print("="*60)
    print("\nKey insights:")
    print("• LoRA is most commonly applied to attention projection layers")
    print("• Different component selections offer different efficiency trade-offs")
    print("• Rank selection significantly impacts parameter count")
    print("• Query and Value projections often provide the best efficiency")
    print("• LoRA can achieve 100-1000x parameter reduction in transformers")
    print("\nNext: Check out the fine-tuning demo for a complete workflow!")


if __name__ == "__main__":
    main()