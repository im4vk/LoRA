"""
Unit tests for LoRA implementation
"""

import unittest
import torch
import torch.nn as nn
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.lora_layer import LoRALayer, MultiLoRALayer, apply_lora_to_linear_layers, count_lora_parameters
from src.utils import LoRAConfig


class TestLoRALayer(unittest.TestCase):
    """Test the basic LoRA layer functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        torch.manual_seed(42)
        self.input_dim = 64
        self.output_dim = 32
        self.rank = 8
        self.alpha = 16.0
        
        self.linear_layer = nn.Linear(self.input_dim, self.output_dim)
        self.lora_layer = LoRALayer(
            original_layer=self.linear_layer,
            rank=self.rank,
            alpha=self.alpha
        )
        
    def test_initialization(self):
        """Test proper initialization of LoRA layer"""
        # Check dimensions
        self.assertEqual(self.lora_layer.lora_A.shape, (self.rank, self.input_dim))
        self.assertEqual(self.lora_layer.lora_B.shape, (self.output_dim, self.rank))
        
        # Check that original weights are frozen
        self.assertFalse(self.linear_layer.weight.requires_grad)
        if self.linear_layer.bias is not None:
            self.assertFalse(self.linear_layer.bias.requires_grad)
            
        # Check that LoRA weights are trainable
        self.assertTrue(self.lora_layer.lora_A.requires_grad)
        self.assertTrue(self.lora_layer.lora_B.requires_grad)
        
        # Check initial values
        # B should be initialized to zeros
        self.assertTrue(torch.allclose(self.lora_layer.lora_B, torch.zeros_like(self.lora_layer.lora_B)))
        
    def test_forward_pass(self):
        """Test forward pass produces correct shapes and values"""
        batch_size = 16
        x = torch.randn(batch_size, self.input_dim)
        
        # Forward pass
        output = self.lora_layer(x)
        
        # Check output shape
        self.assertEqual(output.shape, (batch_size, self.output_dim))
        
        # With B initialized to zeros, output should match original layer
        original_output = self.linear_layer(x)
        self.assertTrue(torch.allclose(output, original_output))
        
    def test_forward_with_lora_update(self):
        """Test forward pass with non-zero LoRA weights"""
        # Set some non-zero LoRA weights
        with torch.no_grad():
            self.lora_layer.lora_A.normal_(0, 0.1)
            self.lora_layer.lora_B.normal_(0, 0.1)
            
        batch_size = 16
        x = torch.randn(batch_size, self.input_dim)
        
        # Compute outputs
        lora_output = self.lora_layer(x)
        original_output = self.linear_layer(x)
        
        # They should be different now
        self.assertFalse(torch.allclose(lora_output, original_output))
        
        # Manual computation of LoRA path
        lora_path = x @ self.lora_layer.lora_A.T @ self.lora_layer.lora_B.T
        expected_output = original_output + lora_path * self.lora_layer.scaling
        
        self.assertTrue(torch.allclose(lora_output, expected_output, atol=1e-6))
        
    def test_merge_unmerge_weights(self):
        """Test weight merging functionality"""
        # Set some LoRA weights
        with torch.no_grad():
            self.lora_layer.lora_A.normal_(0, 0.1)
            self.lora_layer.lora_B.normal_(0, 0.1)
            
        x = torch.randn(4, self.input_dim)
        
        # Get output before merging
        output_before = self.lora_layer(x)
        
        # Store original weights before merging
        original_weight_before = self.linear_layer.weight.clone()
        
        # Merge weights
        self.lora_layer.merge()
        self.assertTrue(self.lora_layer.merged)
        
        # Check that original weights were actually updated
        self.assertFalse(torch.allclose(original_weight_before, self.linear_layer.weight))
        
        # Output should be the same
        output_after_merge = self.lora_layer(x)
        self.assertTrue(torch.allclose(output_before, output_after_merge, atol=1e-6))
        
        # Unmerge weights
        self.lora_layer.unmerge()
        self.assertFalse(self.lora_layer.merged)
        
        # Check that original weights were restored
        self.assertTrue(torch.allclose(original_weight_before, self.linear_layer.weight, atol=1e-6))
        
        # Output should still be the same
        output_after_unmerge = self.lora_layer(x)
        self.assertTrue(torch.allclose(output_before, output_after_unmerge, atol=1e-6))
        
    def test_scaling_factor(self):
        """Test that scaling factor is applied correctly"""
        self.assertEqual(self.lora_layer.scaling, self.alpha / self.rank)
        
    def test_dropout(self):
        """Test dropout functionality"""
        lora_with_dropout = LoRALayer(
            original_layer=nn.Linear(32, 16),
            rank=4,
            alpha=8,
            dropout=0.5
        )
        
        # Check dropout layer exists
        self.assertIsInstance(lora_with_dropout.dropout, nn.Dropout)


class TestMultiLoRALayer(unittest.TestCase):
    """Test the multi-adapter LoRA layer"""
    
    def setUp(self):
        """Set up test fixtures"""
        torch.manual_seed(42)
        self.linear_layer = nn.Linear(32, 16)
        
        self.adapters = {
            'task_a': {'rank': 4, 'alpha': 8},
            'task_b': {'rank': 8, 'alpha': 16},
            'task_c': {'rank': 2, 'alpha': 4}
        }
        
        self.multi_lora = MultiLoRALayer(
            original_layer=self.linear_layer,
            adapters=self.adapters
        )
        
    def test_adapter_creation(self):
        """Test that adapters are created correctly"""
        self.assertEqual(len(self.multi_lora.adapters), 3)
        
        for name, config in self.adapters.items():
            self.assertIn(name, self.multi_lora.adapters)
            adapter = self.multi_lora.adapters[name]
            self.assertEqual(adapter.rank, config['rank'])
            self.assertEqual(adapter.alpha, config['alpha'])
            
    def test_adapter_switching(self):
        """Test switching between adapters"""
        x = torch.randn(4, 32)
        
        # Test with no active adapter
        output_none = self.multi_lora(x)
        original_output = self.linear_layer(x)
        self.assertTrue(torch.allclose(output_none, original_output))
        
        # Test with different adapters
        for adapter_name in self.adapters.keys():
            self.multi_lora.set_active_adapter(adapter_name)
            self.assertEqual(self.multi_lora.active_adapter, adapter_name)
            
            output = self.multi_lora(x)
            self.assertEqual(output.shape, (4, 16))
            
    def test_invalid_adapter(self):
        """Test error handling for invalid adapter names"""
        with self.assertRaises(ValueError):
            self.multi_lora.set_active_adapter('nonexistent_adapter')


class TestUtilityFunctions(unittest.TestCase):
    """Test utility functions"""
    
    def test_apply_lora_to_linear_layers(self):
        """Test applying LoRA to multiple layers"""
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer1 = nn.Linear(32, 16)
                self.layer2 = nn.Linear(16, 8)
                self.activation = nn.ReLU()
                
            def forward(self, x):
                x = self.activation(self.layer1(x))
                x = self.layer2(x)
                return x
                
        model = SimpleModel()
        original_params = sum(p.numel() for p in model.parameters())
        
        # Apply LoRA to all linear layers
        model = apply_lora_to_linear_layers(
            model,
            target_modules=['layer1', 'layer2'],
            rank=4,
            alpha=8
        )
        
        # Check that layers were replaced
        self.assertIsInstance(model.layer1, LoRALayer)
        self.assertIsInstance(model.layer2, LoRALayer)
        
        # Check parameter count
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertLess(trainable_params, original_params)
        
    def test_count_lora_parameters(self):
        """Test parameter counting function"""
        model = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
        )
        
        # Apply LoRA to some layers
        model[0] = LoRALayer(model[0], rank=4, alpha=8)
        model[2] = LoRALayer(model[2], rank=2, alpha=4)
        
        trainable, total, percentage = count_lora_parameters(model)
        
        self.assertIsInstance(trainable, int)
        self.assertIsInstance(total, int)
        self.assertIsInstance(percentage, float)
        
        self.assertLess(trainable, total)
        self.assertGreater(percentage, 0)
        self.assertLess(percentage, 100)


class TestLoRAConfig(unittest.TestCase):
    """Test LoRA configuration class"""
    
    def test_default_config(self):
        """Test default configuration values"""
        config = LoRAConfig()
        
        self.assertEqual(config.rank, 16)
        self.assertEqual(config.alpha, 32.0)
        self.assertEqual(config.dropout, 0.0)
        self.assertEqual(config.target_modules, ["q_proj", "v_proj", "k_proj", "o_proj"])
        self.assertFalse(config.merge_weights)
        
    def test_custom_config(self):
        """Test custom configuration values"""
        config = LoRAConfig(
            rank=8,
            alpha=16.0,
            dropout=0.1,
            target_modules=["linear1", "linear2"],
            merge_weights=True
        )
        
        self.assertEqual(config.rank, 8)
        self.assertEqual(config.alpha, 16.0)
        self.assertEqual(config.dropout, 0.1)
        self.assertEqual(config.target_modules, ["linear1", "linear2"])
        self.assertTrue(config.merge_weights)
        
    def test_to_dict(self):
        """Test conversion to dictionary"""
        config = LoRAConfig(rank=4, alpha=8.0)
        config_dict = config.to_dict()
        
        self.assertIsInstance(config_dict, dict)
        self.assertEqual(config_dict['rank'], 4)
        self.assertEqual(config_dict['alpha'], 8.0)


class TestIntegration(unittest.TestCase):
    """Integration tests"""
    
    def test_end_to_end_training(self):
        """Test a complete training loop with LoRA"""
        # Create a simple model
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 5)
        )
        
        # Apply LoRA
        model[0] = LoRALayer(model[0], rank=4, alpha=8)
        model[2] = LoRALayer(model[2], rank=2, alpha=4)
        
        # Create some data
        x = torch.randn(32, 10)
        y = torch.randint(0, 5, (32,))
        
        # Set up training
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad])
        criterion = nn.CrossEntropyLoss()
        
        # Training step
        model.train()
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        
        # Check that gradients were computed for LoRA parameters
        for module in model:
            if isinstance(module, LoRALayer):
                self.assertIsNotNone(module.lora_A.grad)
                self.assertIsNotNone(module.lora_B.grad)


if __name__ == '__main__':
    unittest.main()