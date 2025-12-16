"""Command-line interface for the IFEval framework."""

import argparse
import json
import logging
import os
import sys
from typing import List, Dict, Any, Optional, Tuple

from ifeval.core.evaluation import Evaluator, InputExample
from ifeval.core.registry import InstructionRegistry
from ifeval.languages.en.instructions import instruction_registry as en_registry
from ifeval.languages.ru.instructions import instruction_registry as ru_registry
from ifeval.utils.config import Config
from ifeval.utils.io import read_input_examples, read_responses, read_responses_list, write_outputs
from ifeval.utils.huggingface import get_default_dataset
from ifeval.utils.model_client import ModelClient


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.
    
    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate instruction following capabilities of language models."
    )
    
    parser.add_argument(
        "--input_data", 
        type=str, 
        required=False,
        help="Path to input data JSONL file containing prompts and instructions. If not provided, the default dataset for the specified language will be used."
    )
    
    parser.add_argument(
        "--input_response_data", 
        type=str, 
        required=False,
        help="Path to JSONL file containing model responses. If not provided and model config is set, responses will be generated automatically."
    )
    
    parser.add_argument(
        "--output_dir", 
        type=str, 
        required=True,
        help="Directory to save evaluation results."
    )
    
    parser.add_argument(
        "--language", 
        type=str, 
        default="en",
        choices=["en", "ru"],  # Will add more languages in the future
        help="Language to evaluate (defaults to English)."
    )
    
    parser.add_argument(
        "--local_dataset",
        type=str,
        help="Path to local dataset JSONL file. If provided, will use local file instead of downloading from HuggingFace."
    )
    
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Enable verbose logging."
    )
    
    parser.add_argument(
        "--config", 
        type=str,
        help="Path to JSON config file."
    )

    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Use legacy evaluation mode."
    )

    parser.add_argument(
        "--pass_k_hard",
        action="store_true",
        help="Compute hard pass@k estimator (counts prompt correct if any provided response follows instructions)."
    )
    parser.add_argument(
        "--pass_k",
        type=int,
        default=None,
        help="Compute smooth pass@k estimator with given k using multiple responses per prompt."
    )
    
    # Model API configuration arguments
    parser.add_argument(
        "--model_name",
        type=str,
        help="Name of the model to use for generating responses."
    )
    
    parser.add_argument(
        "--model_api_url",
        type=str,
        help="API URL for the model endpoint (e.g., https://api.openai.com/v1)."
    )
    
    parser.add_argument(
        "--model_api_key",
        type=str,
        help="API key for authentication. Can also be set via API_KEY or OPENAI_API_KEY environment variable."
    )
    
    parser.add_argument(
        "--model_api_type",
        type=str,
        default="openai",
        choices=["openai", "custom"],
        help="Type of API format (default: openai)."
    )
    
    parser.add_argument(
        "--model_temperature",
        type=float,
        default=0.7,
        help="Temperature for model generation (default: 0.7)."
    )
    
    parser.add_argument(
        "--model_max_tokens",
        type=int,
        default=2048,
        help="Maximum tokens for model generation (default: 2048)."
    )

    return parser.parse_args()


def load_config(args: argparse.Namespace) -> Config:
    """Load configuration from args and config file.
    
    Args:
        args: Command-line arguments.
        
    Returns:
        Configuration object.
    """
    # Start with default config
    config_dict = {
        "strict_mode": True,
        "verbose": args.verbose,
        "language": args.language,
    }
    
    # Override with config file if provided
    if args.config:
        with open(args.config, 'r') as f:
            file_config = json.load(f)
            config_dict.update(file_config)
    
    # Override with command-line args (highest priority)
    if args.input_data:
        config_dict["input_data_path"] = args.input_data
    
    if args.input_response_data:
        config_dict["input_response_path"] = args.input_response_data
    
    if args.output_dir:
        config_dict["output_dir"] = args.output_dir
    if args.pass_k_hard:
        config_dict["pass_k_hard"] = True
    if args.pass_k is not None:
        config_dict["pass_k"] = args.pass_k
    
    # Model API configuration
    if args.model_name:
        config_dict["model_name"] = args.model_name
    if args.model_api_url:
        config_dict["model_api_url"] = args.model_api_url
    if args.model_api_key:
        config_dict["model_api_key"] = args.model_api_key
    if args.model_api_type:
        config_dict["model_api_type"] = args.model_api_type
    if args.model_temperature:
        config_dict["model_temperature"] = args.model_temperature
    if args.model_max_tokens:
        config_dict["model_max_tokens"] = args.model_max_tokens
    
    # Local dataset configuration
    if args.local_dataset:
        config_dict["local_dataset_path"] = args.local_dataset
    
    return Config.from_dict(config_dict)


def get_registry_for_language(language: str) -> InstructionRegistry:
    """Get the instruction registry for a language.
    
    Args:
        language: Language code.
        
    Returns:
        Instruction registry for the language.
        
    Raises:
        ValueError: If the language is not supported.
    """
    if language == "en":
        return en_registry
    elif language == "ru":
        return ru_registry
    else:
        raise ValueError(f"Unsupported language: {language}")


def setup_logging(verbose: bool) -> None:
    """Set up logging.
    
    Args:
        verbose: Whether to enable verbose logging.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def generate_responses(
    config: Config,
    input_examples: List[InputExample],
    save_path: Optional[str] = None
) -> Dict[str, str]:
    """Generate responses using the configured model API.
    
    Args:
        config: Configuration object with model settings.
        input_examples: List of input examples to generate responses for.
        save_path: Optional path to save generated responses to JSONL file.
    
    Returns:
        Dictionary mapping prompts to responses.
    
    Raises:
        ValueError: If model configuration is incomplete.
    """
    # Check if model configuration is provided
    if not config.model_name or not config.model_api_url:
        raise ValueError(
            "Model configuration incomplete. Please provide --model_name and --model_api_url, "
            "or use --input_response_data to provide pre-generated responses."
        )
    
    # Create model client
    client = ModelClient(
        model_name=config.model_name,
        api_url=config.model_api_url,
        api_key=config.model_api_key,
        api_type=config.model_api_type,
    )
    
    logging.info(f"Generating responses using model: {config.model_name}")
    logging.info(f"API URL: {config.model_api_url}")
    
    # Generate responses
    responses = {}
    prompts = [ex.prompt for ex in input_examples]
    
    generated_responses = client.generate_batch(
        prompts,
        temperature=config.model_temperature,
        max_tokens=config.model_max_tokens
    )
    
    # Create response dictionary
    for ex, response in zip(input_examples, generated_responses):
        responses[ex.prompt] = response
    
    # Save responses to file if path is provided
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            for prompt, response in responses.items():
                f.write(json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False) + "\n")
        logging.info(f"Saved generated responses to {save_path}")
    
    return responses


def generate_responses_list(
    config: Config,
    input_examples: List[InputExample],
    num_responses_per_prompt: int = 5,
    save_path: Optional[str] = None
) -> Dict[str, List[str]]:
    """Generate multiple responses per prompt using the configured model API.
    
    Args:
        config: Configuration object with model settings.
        input_examples: List of input examples to generate responses for.
        num_responses_per_prompt: Number of responses to generate per prompt.
        save_path: Optional path to save generated responses to JSONL file.
    
    Returns:
        Dictionary mapping prompts to lists of responses.
    
    Raises:
        ValueError: If model configuration is incomplete.
    """
    # Check if model configuration is provided
    if not config.model_name or not config.model_api_url:
        raise ValueError(
            "Model configuration incomplete. Please provide --model_name and --model_api_url, "
            "or use --input_response_data to provide pre-generated responses."
        )
    
    # Create model client
    client = ModelClient(
        model_name=config.model_name,
        api_url=config.model_api_url,
        api_key=config.model_api_key,
        api_type=config.model_api_type,
    )
    
    logging.info(f"Generating {num_responses_per_prompt} responses per prompt using model: {config.model_name}")
    logging.info(f"API URL: {config.model_api_url}")
    
    # Generate responses
    responses_list = {}
    
    for i, ex in enumerate(input_examples):
        logging.info(f"Generating responses for prompt {i + 1}/{len(input_examples)}")
        prompt_responses = []
        
        for j in range(num_responses_per_prompt):
            try:
                response = client.generate(
                    ex.prompt,
                    temperature=config.model_temperature,
                    max_tokens=config.model_max_tokens
                )
                prompt_responses.append(response)
            except Exception as e:
                logging.error(f"Failed to generate response {j + 1} for prompt {i + 1}: {e}")
                prompt_responses.append("")  # Append empty string on failure
        
        responses_list[ex.prompt] = prompt_responses
    
    # Save responses to file if path is provided
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            for prompt, responses in responses_list.items():
                f.write(json.dumps({"prompt": prompt, "responses": responses}, ensure_ascii=False) + "\n")
        logging.info(f"Saved generated responses to {save_path}")
    
    return responses_list


def run_evaluation(config: Config) -> Tuple[float, float]:
    """Run instruction following evaluation.
    
    Args:
        config: Configuration object.
        
    Returns:
        Tuple of (strict_accuracy, loose_accuracy)
    """
    # Create output directory if it doesn't exist
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Get registry for the specified language
    registry = get_registry_for_language(config.language)
    
    # Create evaluator
    evaluator = Evaluator(registry)
    
    # Load input examples
    if hasattr(config, "input_data_path") and config.input_data_path:
        # Load data from specified file
        input_examples = read_input_examples(config.input_data_path)
        logging.info(f"Loaded input examples from {config.input_data_path}")
    else:
        # Use default dataset for the language (local or HuggingFace)
        input_examples = get_default_dataset(
            config.language, 
            local_dataset_path=config.local_dataset_path
        )
        if config.local_dataset_path:
            logging.info(f"Loaded local dataset from {config.local_dataset_path}")
        else:
            logging.info(f"Using default dataset for language: {config.language} (from HuggingFace)")
    
    # Load or generate responses
    if hasattr(config, "input_response_path") and config.input_response_path:
        # Load responses from file
        responses = read_responses(config.input_response_path)
        logging.info(f"Loaded responses from {config.input_response_path}")
    elif config.model_name and config.model_api_url:
        # Generate responses using model API
        response_save_path = os.path.join(config.output_dir, "generated_responses.jsonl") if config.output_dir else None
        responses = generate_responses(config, input_examples, save_path=response_save_path)
        logging.info(f"Generated {len(responses)} responses using model API")
    else:
        raise ValueError(
            "Either --input_response_data must be provided, or model configuration "
            "(--model_name and --model_api_url) must be set."
        )
    
    # Run evaluation
    report, all_outputs = evaluator.evaluate(input_examples, responses)
    
    # Print report
    evaluator.print_report(report)
    
    # Write report and outputs to files
    if config.output_dir:
        for output_key, outputs in all_outputs.items():
            output_path = os.path.join(config.output_dir, f"{output_key}.jsonl")
            write_outputs(output_path, outputs)
            logging.info(f"Generated: {output_path}")
        
        with open(os.path.join(config.output_dir, f"metrics_report.json"), 'w') as f:
            f.write(
                json.dumps(
                    report, indent=4
                )
            )
    
    # Return accuracies
    strict_metrics = report.get("eval_results_strict", {})
    loose_metrics = report.get("eval_results_loose", {})
    return strict_metrics.get("prompt_accuracy", 0.0), loose_metrics.get("prompt_accuracy", 0.0)

def run_pass_at_k(config: Config) -> None:
    """Run pass@k evaluation, writing reports and outputs."""
    os.makedirs(config.output_dir, exist_ok=True)
    logging.info("Running pass@k evaluation...")
    registry = get_registry_for_language(config.language)
    if getattr(config, "input_data_path", None):
        input_examples = read_input_examples(config.input_data_path)
        logging.info(f"Loaded input examples from {config.input_data_path}")
    else:
        input_examples = get_default_dataset(
            config.language,
            local_dataset_path=config.local_dataset_path
        )
        if config.local_dataset_path:
            logging.info(f"Loaded local dataset from {config.local_dataset_path}")
        else:
            logging.info(f"Using default dataset for language: {config.language} (from HuggingFace)")
    
    # Load or generate responses list
    if hasattr(config, "input_response_path") and config.input_response_path:
        # Load responses from file
        responses_list = read_responses_list(config.input_response_path)
        logging.info(f"Loaded responses from {config.input_response_path}")
    elif config.model_name and config.model_api_url:
        # Generate responses using model API
        # For pass@k, we need multiple responses per prompt
        num_responses = max(config.pass_k or 5, 5)  # Default to 5 or use pass_k value
        response_save_path = os.path.join(config.output_dir, "generated_responses_list.jsonl") if config.output_dir else None
        responses_list = generate_responses_list(
            config, 
            input_examples, 
            num_responses_per_prompt=num_responses,
            save_path=response_save_path
        )
        logging.info(f"Generated {len(responses_list)} prompt responses using model API")
    else:
        raise ValueError(
            "Either --input_response_data must be provided, or model configuration "
            "(--model_name and --model_api_url) must be set."
        )
    
    evaluator = Evaluator(registry)

    metrics: Dict[str, Any] = {}
    if config.pass_k_hard:
        report_hard, outputs_hard = evaluator.evaluate_pass_at_k_hard(input_examples, responses_list)
        strict = report_hard.get("eval_results_strict", {})
        logging.info(
            f"pass@k hard prompt_accuracy: {strict.get('prompt_accuracy', 0.0):.4f}, "
            f"instruction_accuracy: {strict.get('instruction_accuracy', 0.0):.4f}"
        )
        if config.output_dir:
            hard_out = os.path.join(config.output_dir, "pass_at_k_hard.jsonl")
            write_outputs(hard_out, outputs_hard)
            logging.info(f"Generated: {hard_out}")
        metrics["pass_at_k_hard"] = report_hard

    if config.pass_k is not None:
        report_smooth, outputs_smooth = evaluator.evaluate_pass_at_k(input_examples, responses_list, k=config.pass_k)
        loose = report_smooth.get("eval_results_loose", {})
        logging.info(
            f"pass@{config.pass_k} smoothed prompt_accuracy: {loose.get('prompt_accuracy', 0.0):.4f}, "
            f"instruction_accuracy: {loose.get('instruction_accuracy', 0.0):.4f}"
        )
        if config.output_dir:
            smooth_out = os.path.join(config.output_dir, f"pass_at_{config.pass_k}.jsonl")
            write_outputs(smooth_out, outputs_smooth)
            logging.info(f"Generated: {smooth_out}")
        metrics[f"pass_at_{config.pass_k}"] = report_smooth

    if config.output_dir and metrics:
        metrics_path = os.path.join(config.output_dir, "pass_at_k_metrics_report.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)
        logging.info(f"Generated: {metrics_path}")

def main() -> None:
    """Main entry point."""
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    config = load_config(args)
    
    # Set up logging
    setup_logging(config.verbose)
    
    # Log configuration
    logging.info(f"Configuration: {config}")
    
    # Standard strict/loose evaluation (skip if only pass@k requested)
    if not config.pass_k_hard and config.pass_k is None:
        strict_accuracy, loose_accuracy = run_evaluation(config)
        logging.info(f"Strict accuracy: {strict_accuracy:.4f}")
        logging.info(f"Loose accuracy: {loose_accuracy:.4f}")

    # pass@k evaluation (requires responses JSONL with 'responses' lists)
    if config.pass_k_hard or config.pass_k is not None:
        run_pass_at_k(config)

    # Return success
    return 0


if __name__ == "__main__":
    sys.exit(main())