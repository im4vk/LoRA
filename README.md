# LoRA (Low-Rank Adaptation) Demo

A comprehensive implementation of LoRA from scratch, demonstrating how to efficiently fine-tune large neural networks using low-rank decomposition.

## What is LoRA?

LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning technique that reduces the number of trainable parameters for downstream tasks. Instead of fine-tuning all parameters of a pre-trained model, LoRA freezes the original weights and injects trainable rank decomposition matrices into each layer.

### Key Concepts

1. **Parameter Efficiency**: Instead of updating all parameters, LoRA only trains a small subset
2. **Low-Rank Decomposition**: Uses two smaller matrices (A and B) to approximate weight updates
3. **Preservation**: Original model weights remain frozen and unchanged
4. **Modularity**: LoRA adapters can be easily added/removed

### Mathematical Foundation

For a pre-trained weight matrix W ∈ ℝᵈˣᵏ, LoRA represents the weight update as:

```
W' = W + BA
```

Where:
- W: Original frozen weights (d × k)
- B: Trainable matrix (d × r) 
- A: Trainable matrix (r × k)
- r: Rank (r << min(d, k))

The forward pass becomes:
```
h = Wx + BAx = Wx + B(Ax)
```

## Project Structure

```
lora-demo/
├── README.md
├── requirements.txt
├── src/
│   ├── lora_layer.py      # Core LoRA implementation
│   ├── models.py          # Example models with LoRA
│   └── utils.py           # Helper functions
├── examples/
│   ├── basic_example.py   # Simple LoRA usage
│   ├── transformer_example.py  # Advanced transformer example
│   └── fine_tuning_demo.py     # Complete fine-tuning workflow
├── docs/
│   └── lora_theory.md     # Detailed theoretical explanation
└── tests/
    └── test_lora.py       # Unit tests
```

## Installation

```bash
cd lora-demo
pip install -r requirements.txt
```

## Quick Start

```python
from src.lora_layer import LoRALayer
import torch.nn as nn

# Original linear layer
original_layer = nn.Linear(768, 256)

# Add LoRA adaptation
lora_layer = LoRALayer(original_layer, rank=16, alpha=32)

# Use like any PyTorch layer
output = lora_layer(input_tensor)
```

## Examples

1. **Basic Example**: Simple demonstration of LoRA on a linear layer
2. **Transformer Example**: LoRA applied to attention layers in a transformer
3. **Fine-tuning Demo**: Complete workflow for fine-tuning a model with LoRA

## Benefits of LoRA

- **Memory Efficient**: Reduces trainable parameters by 10,000x
- **Fast Training**: Faster convergence due to fewer parameters
- **Modular**: Easy to switch between different adaptations
- **Storage Efficient**: Multiple task-specific adapters can be stored separately

## Run the Demo

```bash
# Basic example
python examples/basic_example.py

# Transformer example
python examples/transformer_example.py

# Complete fine-tuning workflow
python examples/fine_tuning_demo.py
```