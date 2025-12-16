#!/usr/bin/env python3
"""
Model Manager CLI - Manage custom models and run evaluations.

Usage:
    python model_manager.py add-model <name> <api_type> <api_key> [--base-url URL] [--model-id ID]
    python model_manager.py list-models
    python model_manager.py remove-model <name>
    python model_manager.py test-model <name> <data_file> [--prompt-type TYPE] [--max-examples N]
    python model_manager.py export-config <output_path>
    python model_manager.py import-config <input_path>
"""

import sys
import argparse
from pathlib import Path
from model_config import get_config_manager, ModelConfigManager
from run_baseline import AnswerPredictor


def add_model(args):
    """Add a new model configuration."""
    manager = get_config_manager()
    manager.add_model(
        name=args.name,
        api_type=args.api_type,
        api_key=args.api_key,
        base_url=args.base_url,
        model_id=args.model_id
    )
    print(f"✓ Model '{args.name}' added successfully!")


def list_models(args):
    """List all configured models."""
    manager = get_config_manager()
    models = manager.list_models()

    if not models:
        print("No models configured yet.")
        return

    print("\nConfigured Models:")
    print("-" * 80)
    for model_name in models:
        config = manager.get_model(model_name)
        print(f"  Name: {config.name}")
        print(f"    API Type: {config.api_type}")
        print(f"    Model ID: {config.model_id}")
        if config.base_url:
            print(f"    Base URL: {config.base_url}")
        print()


def remove_model(args):
    """Remove a model configuration."""
    manager = get_config_manager()
    if manager.remove_model(args.name):
        print(f"✓ Model '{args.name}' removed successfully!")
    else:
        print(f"✗ Model '{args.name}' not found.")


def test_model(args):
    """Test a model with evaluation."""
    manager = get_config_manager()
    config = manager.get_model(args.name)

    if not config:
        print(f"✗ Model '{args.name}' not found.")
        print(f"Available models: {manager.list_models()}")
        return

    # Check if data file exists
    if not Path(args.data_file).exists():
        print(f"✗ Data file '{args.data_file}' not found.")
        return

    print(f"\n{'='*80}")
    print(f"Testing Model: {args.name}")
    print(f"{'='*80}")
    print(f"API Type: {config.api_type}")
    print(f"Model ID: {config.model_id}")
    if config.base_url:
        print(f"Base URL: {config.base_url}")
    print(f"Data File: {args.data_file}")
    print(f"Prompt Type: {args.prompt_type}")
    if args.max_examples:
        print(f"Max Examples: {args.max_examples}")
    print(f"{'='*80}\n")

    # Run evaluation
    predictor = AnswerPredictor(
        data_filename=args.data_file,
        model_name=args.name,
        prompt_type=args.prompt_type,
        max_examples=args.max_examples,
        verbose=args.verbose,
        seed=args.seed
    )

    try:
        predictor.main()
        print(f"\n✓ Evaluation completed successfully!")
    except Exception as e:
        print(f"\n✗ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()


def export_config(args):
    """Export configurations to a file."""
    manager = get_config_manager()
    manager.export_config(args.output_path)
    print(f"✓ Configurations exported to '{args.output_path}'")


def import_config(args):
    """Import configurations from a file."""
    manager = get_config_manager()
    if not Path(args.input_path).exists():
        print(f"✗ Input file '{args.input_path}' not found.")
        return

    manager.import_config(args.input_path)
    print(f"✓ Configurations imported from '{args.input_path}'")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Model Manager - Manage custom models and run evaluations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Add a custom OpenAI-compatible model
  python model_manager.py add-model my-model openai sk-xxx --base-url https://api.example.com/v1 --model-id gpt-3.5-turbo

  # List all configured models
  python model_manager.py list-models

  # Test a model
  python model_manager.py test-model my-model data/gpqa_main.csv --prompt-type zero_shot --max-examples 10

  # Export configurations
  python model_manager.py export-config backup.json

  # Import configurations
  python model_manager.py import-config backup.json
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Add model command
    add_parser = subparsers.add_parser('add-model', help='Add a new model configuration')
    add_parser.add_argument('name', help='Model name')
    add_parser.add_argument('api_type', choices=['openai', 'anthropic', 'custom'], help='API type')
    add_parser.add_argument('api_key', help='API key')
    add_parser.add_argument('--base-url', help='Base URL for custom endpoints')
    add_parser.add_argument('--model-id', help='Model ID to use in API calls (defaults to name)')
    add_parser.set_defaults(func=add_model)

    # List models command
    list_parser = subparsers.add_parser('list-models', help='List all configured models')
    list_parser.set_defaults(func=list_models)

    # Remove model command
    remove_parser = subparsers.add_parser('remove-model', help='Remove a model configuration')
    remove_parser.add_argument('name', help='Model name')
    remove_parser.set_defaults(func=remove_model)

    # Test model command
    test_parser = subparsers.add_parser('test-model', help='Test a model with evaluation')
    test_parser.add_argument('name', help='Model name')
    test_parser.add_argument('data_file', help='Path to data file (CSV)')
    test_parser.add_argument('--prompt-type', default='zero_shot',
                            choices=['zero_shot', '5_shot', 'zero_shot_chain_of_thought',
                                   'chain_of_thought', 'self_consistency', 'retrieval', 'retrieval_content'],
                            help='Prompt type for evaluation')
    test_parser.add_argument('--max-examples', type=int, help='Maximum number of examples to evaluate')
    test_parser.add_argument('--verbose', action='store_true', help='Verbose output')
    test_parser.add_argument('--seed', type=int, default=0, help='Random seed')
    test_parser.set_defaults(func=test_model)

    # Export config command
    export_parser = subparsers.add_parser('export-config', help='Export configurations to a file')
    export_parser.add_argument('output_path', help='Output file path')
    export_parser.set_defaults(func=export_config)

    # Import config command
    import_parser = subparsers.add_parser('import-config', help='Import configurations from a file')
    import_parser.add_argument('input_path', help='Input file path')
    import_parser.set_defaults(func=import_config)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    args.func(args)


if __name__ == '__main__':
    main()
