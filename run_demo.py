#!/usr/bin/env python3
"""
LoRA Demo Runner

This script provides an easy way to run all the LoRA demonstrations.
Choose which demos to run interactively or run all of them.
"""

import sys
import os
import subprocess
import argparse

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__)))


def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'torch',
        'numpy', 
        'matplotlib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for pkg in missing_packages:
            print(f"   - {pkg}")
        print("\nPlease install them using:")
        print("pip install -r requirements.txt")
        return False
    
    print("✅ All required packages are installed!")
    return True


def run_basic_example():
    """Run the basic LoRA example"""
    print("\n" + "="*60)
    print("🚀 Running Basic LoRA Example")
    print("="*60)
    
    try:
        subprocess.run([sys.executable, "examples/basic_example.py"], check=True)
        print("✅ Basic example completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Basic example failed with error: {e}")
        return False
    return True


def run_transformer_example():
    """Run the transformer LoRA example"""
    print("\n" + "="*60)
    print("🚀 Running Transformer LoRA Example")
    print("="*60)
    
    try:
        subprocess.run([sys.executable, "examples/transformer_example.py"], check=True)
        print("✅ Transformer example completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Transformer example failed with error: {e}")
        return False
    return True


def run_fine_tuning_demo():
    """Run the complete fine-tuning demo"""
    print("\n" + "="*60)
    print("🚀 Running Complete Fine-tuning Demo")
    print("="*60)
    print("⚠️  This demo includes training and may take a few minutes...")
    
    try:
        subprocess.run([sys.executable, "examples/fine_tuning_demo.py"], check=True)
        print("✅ Fine-tuning demo completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Fine-tuning demo failed with error: {e}")
        return False
    return True


def run_tests():
    """Run the unit tests"""
    print("\n" + "="*60)
    print("🧪 Running Unit Tests")
    print("="*60)
    
    try:
        subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], check=True)
        print("✅ All tests passed!")
    except subprocess.CalledProcessError:
        try:
            # Fallback to unittest if pytest is not available
            subprocess.run([sys.executable, "-m", "unittest", "tests.test_lora", "-v"], check=True)
            print("✅ All tests passed!")
        except subprocess.CalledProcessError as e:
            print(f"❌ Tests failed with error: {e}")
            return False
    return True


def interactive_menu():
    """Show interactive menu for demo selection"""
    while True:
        print("\n" + "="*60)
        print("🎯 LoRA Demo Selection Menu")
        print("="*60)
        print("1. Basic LoRA Example (fundamental concepts)")
        print("2. Transformer LoRA Example (attention layers)")
        print("3. Complete Fine-tuning Demo (full workflow)")
        print("4. Run Unit Tests")
        print("5. Run All Demos")
        print("6. Exit")
        print("-" * 60)
        
        choice = input("Select an option (1-6): ").strip()
        
        if choice == '1':
            run_basic_example()
        elif choice == '2':
            run_transformer_example()
        elif choice == '3':
            run_fine_tuning_demo()
        elif choice == '4':
            run_tests()
        elif choice == '5':
            run_all_demos()
            break
        elif choice == '6':
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please select 1-6.")


def run_all_demos():
    """Run all demonstrations in sequence"""
    print("\n" + "🌟" * 20)
    print("🚀 Running Complete LoRA Demo Suite")
    print("🌟" * 20)
    
    demos = [
        ("Basic Example", run_basic_example),
        ("Transformer Example", run_transformer_example), 
        ("Fine-tuning Demo", run_fine_tuning_demo),
        ("Unit Tests", run_tests)
    ]
    
    results = []
    
    for name, demo_func in demos:
        print(f"\n📋 Starting: {name}")
        success = demo_func()
        results.append((name, success))
        
        if not success:
            print(f"⚠️  {name} failed, but continuing with remaining demos...")
    
    # Summary
    print("\n" + "="*60)
    print("📊 Demo Results Summary")
    print("="*60)
    
    for name, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{name:<25} {status}")
    
    total_passed = sum(1 for _, success in results if success)
    print(f"\nOverall: {total_passed}/{len(results)} demos passed")
    
    if total_passed == len(results):
        print("\n🎉 Congratulations! All demos completed successfully!")
        print("You now have a complete understanding of LoRA implementation and usage.")
    else:
        print(f"\n⚠️  {len(results) - total_passed} demo(s) failed. Check the output above for details.")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="LoRA Demo Runner")
    parser.add_argument('--all', action='store_true', help='Run all demos without interaction')
    parser.add_argument('--basic', action='store_true', help='Run only basic example')
    parser.add_argument('--transformer', action='store_true', help='Run only transformer example')
    parser.add_argument('--fine-tuning', action='store_true', help='Run only fine-tuning demo')
    parser.add_argument('--tests', action='store_true', help='Run only unit tests')
    
    args = parser.parse_args()
    
    print("🎯 Welcome to the LoRA (Low-Rank Adaptation) Demo!")
    print("This demo will teach you how to implement and use LoRA for efficient fine-tuning.")
    
    # Check dependencies first
    if not check_dependencies():
        return 1
    
    # Handle command line arguments
    if args.all:
        run_all_demos()
    elif args.basic:
        run_basic_example()
    elif args.transformer:
        run_transformer_example()
    elif args.fine_tuning:
        run_fine_tuning_demo()
    elif args.tests:
        run_tests()
    else:
        # Interactive mode
        interactive_menu()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())