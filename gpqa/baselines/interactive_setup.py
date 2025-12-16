#!/usr/bin/env python3
"""
Interactive setup script for custom model configuration.
"""

import os
import sys
from pathlib import Path
from model_config import get_config_manager


def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_menu(options):
    """Print a menu and return the selected option."""
    print()
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    print()

    while True:
        try:
            choice = int(input("Enter your choice: "))
            if 1 <= choice <= len(options):
                return choice
            print(f"Please enter a number between 1 and {len(options)}")
        except ValueError:
            print("Please enter a valid number")


def add_model_interactive():
    """Interactively add a new model."""
    print_header("Add New Model")

    name = input("Enter model name (e.g., gpt-4, my-local-model): ").strip()
    if not name:
        print("Model name cannot be empty")
        return

    print("\nSelect API type:")
    api_types = ["openai", "anthropic", "custom"]
    api_choice = print_menu(api_types)
    api_type = api_types[api_choice - 1]

    api_key = input("Enter API key: ").strip()
    if not api_key:
        print("API key cannot be empty")
        return

    base_url = input("Enter base URL (optional, press Enter to skip): ").strip()
    base_url = base_url if base_url else None

    model_id = input("Enter model ID (optional, defaults to model name): ").strip()
    model_id = model_id if model_id else None

    manager = get_config_manager()
    manager.add_model(
        name=name,
        api_type=api_type,
        api_key=api_key,
        base_url=base_url,
        model_id=model_id
    )

    print(f"\n✓ Model '{name}' added successfully!")


def list_models_interactive():
    """List all configured models."""
    print_header("Configured Models")

    manager = get_config_manager()
    models = manager.list_models()

    if not models:
        print("No models configured yet.")
        return

    for model_name in models:
        config = manager.get_model(model_name)
        print(f"\n  Name: {config.name}")
        print(f"    API Type: {config.api_type}")
        print(f"    Model ID: {config.model_id}")
        if config.base_url:
            print(f"    Base URL: {config.base_url}")
        print(f"    API Key: {'*' * (len(config.api_key) - 4) + config.api_key[-4:]}")


def test_model_interactive():
    """Interactively test a model."""
    print_header("Test Model")

    manager = get_config_manager()
    models = manager.list_models()

    if not models:
        print("No models configured. Please add a model first.")
        return

    print("Available models:")
    choice = print_menu(models)
    model_name = models[choice - 1]

    config = manager.get_model(model_name)
    print(f"\nSelected model: {model_name}")
    print(f"  API Type: {config.api_type}")
    print(f"  Model ID: {config.model_id}")
    if config.base_url:
        print(f"  Base URL: {config.base_url}")

    # Check for data file
    data_file = input("\nEnter data file path (e.g., ../dataset/gpqa_main.csv): ").strip()
    if not Path(data_file).exists():
        print(f"Error: Data file not found: {data_file}")
        return

    print("\nSelect prompt type:")
    prompt_types = [
        "zero_shot",
        "5_shot",
        "zero_shot_chain_of_thought",
        "chain_of_thought",
        "self_consistency",
        "retrieval",
        "retrieval_content"
    ]
    prompt_choice = print_menu(prompt_types)
    prompt_type = prompt_types[prompt_choice - 1]

    max_examples_input = input("Enter max examples (optional, press Enter for all): ").strip()
    max_examples = int(max_examples_input) if max_examples_input else None

    verbose = input("Enable verbose output? (y/n): ").strip().lower() == 'y'

    print("\n" + "=" * 60)
    print("Starting evaluation...")
    print("=" * 60)

    from run_baseline import AnswerPredictor

    try:
        predictor = AnswerPredictor(
            data_filename=data_file,
            model_name=model_name,
            prompt_type=prompt_type,
            max_examples=max_examples,
            verbose=verbose,
            seed=0
        )
        predictor.main()
        print("\n✓ Evaluation completed successfully!")
    except Exception as e:
        print(f"\n✗ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()


def remove_model_interactive():
    """Interactively remove a model."""
    print_header("Remove Model")

    manager = get_config_manager()
    models = manager.list_models()

    if not models:
        print("No models configured.")
        return

    print("Available models:")
    choice = print_menu(models)
    model_name = models[choice - 1]

    confirm = input(f"Are you sure you want to remove '{model_name}'? (y/n): ").strip().lower()
    if confirm == 'y':
        manager.remove_model(model_name)
        print(f"✓ Model '{model_name}' removed successfully!")
    else:
        print("Cancelled.")


def export_config_interactive():
    """Interactively export configurations."""
    print_header("Export Configuration")

    output_path = input("Enter output file path (default: model_configs_backup.json): ").strip()
    output_path = output_path if output_path else "model_configs_backup.json"

    manager = get_config_manager()
    manager.export_config(output_path)
    print(f"✓ Configurations exported to '{output_path}'")


def import_config_interactive():
    """Interactively import configurations."""
    print_header("Import Configuration")

    input_path = input("Enter input file path: ").strip()

    if not Path(input_path).exists():
        print(f"Error: File not found: {input_path}")
        return

    manager = get_config_manager()
    manager.import_config(input_path)
    print(f"✓ Configurations imported from '{input_path}'")


def show_quick_examples():
    """Show quick examples."""
    print_header("Quick Examples")

    examples = [
        ("Add OpenAI model",
         "python model_manager.py add-model gpt-4 openai sk-your-key"),

        ("Add local model (LM Studio)",
         "python model_manager.py add-model local-model openai sk-dummy --base-url http://localhost:8000/v1 --model-id gpt-3.5-turbo"),

        ("List models",
         "python model_manager.py list-models"),

        ("Test model",
         "python model_manager.py test-model gpt-4 data/gpqa_main.csv --prompt-type zero_shot --max-examples 10"),

        ("Export config",
         "python model_manager.py export-config backup.json"),
    ]

    for title, cmd in examples:
        print(f"\n  {title}:")
        print(f"    $ {cmd}")


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("  GPQA Custom Model Manager - Interactive Setup")
    print("=" * 60)

    while True:
        options = [
            "Add a new model",
            "List all models",
            "Test a model",
            "Remove a model",
            "Export configurations",
            "Import configurations",
            "Show quick examples",
            "Exit"
        ]

        print("\nWhat would you like to do?")
        choice = print_menu(options)

        if choice == 1:
            add_model_interactive()
        elif choice == 2:
            list_models_interactive()
        elif choice == 3:
            test_model_interactive()
        elif choice == 4:
            remove_model_interactive()
        elif choice == 5:
            export_config_interactive()
        elif choice == 6:
            import_config_interactive()
        elif choice == 7:
            show_quick_examples()
        elif choice == 8:
            print("\nGoodbye!")
            break


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
