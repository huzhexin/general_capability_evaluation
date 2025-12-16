"""Dataset utilities for instruction following evaluation."""

import json
import os
from typing import List, Optional

from datasets import load_dataset

from ifeval.core.evaluation import InputExample
from ifeval.core import use_legacy_behavior
from ifeval.utils.io import read_input_examples


def get_default_dataset(language: str = "en", local_dataset_path: Optional[str] = None) -> List[InputExample]:
    """
    Load the default dataset for a language.
    
    Args:
        language: Language code, either "en" or "ru". Defaults to "en".
        local_dataset_path: Optional path to a local JSONL dataset file. 
                           If provided, will load from local file instead of HuggingFace.
        
    Returns:
        List of InputExample objects.
        
    Raises:
        ValueError: If the dataset for the specified language cannot be loaded.
        FileNotFoundError: If local_dataset_path is provided but file doesn't exist.
    """
    # If local dataset path is provided, load from local file
    if local_dataset_path:
        if not os.path.exists(local_dataset_path):
            raise FileNotFoundError(f"Local dataset file not found: {local_dataset_path}")
        return read_input_examples(local_dataset_path)
    
    # Otherwise, try to load from HuggingFace
    # if language == 'ru':
    #     language = 'ru' if use_legacy_behavior() else "ru_v2"
    try:
        # Load the dataset from HuggingFace
        data_files = {"test": f"{language}.jsonl"}
        dataset = load_dataset("kaleinaNyan/instruction-following-eval", data_files=data_files)
        
        # Default to the validation split
        dataset = dataset["test"]
        
        # Parse the examples
        examples = []
        for item in dataset:
            # Parse the content field which contains the JSON string
            content = json.loads(item["content"])
            
            examples.append(
                InputExample(
                    instruction_id_list=content["instruction_id_list"],
                    prompt=content["prompt"],
                    kwargs=content["kwargs"],
                )
            )
        
        return examples
    
    except Exception as e:
        raise ValueError(f"Failed to load dataset for {language}: {e}")