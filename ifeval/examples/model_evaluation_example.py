"""Example demonstrating how to use IFEval with custom model API configuration."""

import os
import json

from ifeval.core.evaluation import Evaluator, InputExample
from ifeval.languages.en.instructions import instruction_registry
from ifeval.utils.config import Config
from ifeval.utils.model_client import ModelClient
from ifeval.utils.huggingface import get_default_dataset


def main():
    """Example: Evaluate a model using custom API configuration."""
    
    # Example 1: Using command-line arguments
    # Run this command:
    # python -m ifeval.cli \
    #     --model_name "gpt-3.5-turbo" \
    #     --model_api_url "https://api.openai.com/v1" \
    #     --model_api_key "your-api-key-here" \
    #     --output_dir "output" \
    #     --language en \
    #     --verbose
    
    # Example 2: Using Python API
    # Configure your model
    config = Config(
        model_name="gpt-3.5-turbo",
        model_api_url="https://api.openai.com/v1",
        model_api_key="your-api-key-here",  # Or set via API_KEY env var
        model_api_type="openai",
        model_temperature=0.7,
        model_max_tokens=2048,
        language="en",
        output_dir="output",
        verbose=True
    )
    
    # Create model client
    client = ModelClient(
        model_name=config.model_name,
        api_url=config.model_api_url,
        api_key=config.model_api_key,
        api_type=config.model_api_type
    )
    
    # Load input examples (or use default dataset)
    input_examples = get_default_dataset(config.language)
    
    # Generate responses
    print(f"Generating responses for {len(input_examples)} prompts...")
    responses = {}
    for i, ex in enumerate(input_examples):
        print(f"Processing {i + 1}/{len(input_examples)}")
        try:
            response = client.generate(
                ex.prompt,
                temperature=config.model_temperature,
                max_tokens=config.model_max_tokens
            )
            responses[ex.prompt] = response
        except Exception as e:
            print(f"Error generating response for prompt {i + 1}: {e}")
            responses[ex.prompt] = ""
    
    # Save generated responses (optional)
    os.makedirs(config.output_dir, exist_ok=True)
    responses_file = os.path.join(config.output_dir, "generated_responses.jsonl")
    with open(responses_file, 'w', encoding='utf-8') as f:
        for prompt, response in responses.items():
            f.write(json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False) + "\n")
    print(f"Saved responses to {responses_file}")
    
    # Run evaluation
    evaluator = Evaluator(instruction_registry)
    report, all_outputs = evaluator.evaluate(input_examples, responses)
    
    # Print results
    evaluator.print_report(report)
    
    strict_accuracy = report["eval_results_strict"]["prompt_accuracy"]
    loose_accuracy = report["eval_results_loose"]["prompt_accuracy"]
    
    print(f"\nEvaluation Results:")
    print(f"Strict accuracy: {strict_accuracy:.4f}")
    print(f"Loose accuracy: {loose_accuracy:.4f}")


if __name__ == "__main__":
    main()

