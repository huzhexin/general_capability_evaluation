from dataclasses import dataclass
from enum import Enum
import json
import pandas as pd
import argparse
import os
from tqdm import tqdm
import re
from typing import Union, Optional, Tuple, List

from evaluator import ask_llm_aime, ask_llm_math500
from utils.llm import LLM
from utils.logger import Logger

AIME_DATASET = 'resources/test.jsonl' # 这里输入数据集
PROMPT = 'Given the problem above, reply with the number inside \\boxed{} to provide the final answer.' # 这里给system prompt
MATH500_PROMPT = 'Given the problem above, reply with the answer inside \\boxed{} to provide the final answer.' # MATH500 prompt
DEFAULT_MAX_TOKENS = 16000      # 默认最大token数量
DEFAULT_TIMEOUT_SECS = 10 * 60  # 10 minutes timeout
DEFAULT_PROBLEM_TRIES = 1


class ResultType(Enum):
    CORRECT = "correct"
    WRONG = "wrong"
    MISSING = "missing"


@dataclass
class AIMEResult:
    problem_id: str
    problem_text: str
    response_text: Optional[str]
    response_answer: Optional[Union[int, str]]
    expected_answer: Union[int, str]
    generated_tokens: Optional[int]
    result_type: ResultType
    
    @classmethod
    def from_dict(cls, data: dict) -> 'AIMEResult':
        return cls(
            problem_id=data['problem_id'],
            problem_text=data['problem_text'],
            response_text=data.get('response_text'),
            response_answer=data.get('response_answer'),
            expected_answer=data['expected_answer'],
            generated_tokens=data.get('generated_tokens'),
            result_type=ResultType(data['result_type'])
        )
    
    def to_dict(self) -> dict:
        return {
            'problem_id': self.problem_id,
            'problem_text': self.problem_text,
            'response_text': self.response_text,
            'response_answer': self.response_answer,
            'expected_answer': self.expected_answer,
            'generated_tokens': self.generated_tokens,
            'result_type': self.result_type.value
        }


def sanitize_filename(filename: str) -> str:
    return re.sub(r'[<>:"|?*\\/]', '-', filename)


def load_aime_dataset() -> List[Tuple[str, str, Union[int, str]]]:
    # Determine file format based on extension
    if AIME_DATASET.endswith('.parquet'):
        dataset = pd.read_parquet(AIME_DATASET)
    elif AIME_DATASET.endswith('.jsonl'):
        dataset = pd.read_json(AIME_DATASET, lines=True)
    else:
        raise ValueError(f"Unsupported file format: {AIME_DATASET}. Supported formats: .parquet, .jsonl")

    # Print dataset fields
    Logger.info('load_aime_dataset', f'Dataset columns: {list(dataset.columns)}')
    Logger.info('load_aime_dataset', f'Dataset shape: {dataset.shape}')

    # # Print first 5 rows
    # Logger.info('load_aime_dataset', f'First {min(5, len(dataset))} rows:')
    # print(dataset.head(5).to_string())

    ids = dataset['unique_id'].astype(str).tolist()
    problems = dataset['problem'].tolist()
    # Try to convert to int, if it fails, keep as string (for MATH500)
    answers = []
    for answer in dataset['answer'].tolist():
        try:
            answers.append(int(answer))
        except (ValueError, TypeError):
            answers.append(str(answer))
    return list(zip(ids, problems, answers))


def calculate_stats(results: List[AIMEResult]) -> dict:
    total_attempts = len(results)
    correct = sum(1 for r in results if r.result_type == ResultType.CORRECT)
    wrong = sum(1 for r in results if r.result_type == ResultType.WRONG)
    missing = sum(1 for r in results if r.result_type == ResultType.MISSING)
    
    # Calculate per-problem stats
    problem_results = {}
    for result in results:
        if result.problem_id not in problem_results:
            problem_results[result.problem_id] = []
        problem_results[result.problem_id].append(result)
    
    total_problems = len(problem_results)
    problems_with_correct = sum(
        1 for attempts in problem_results.values() 
        if any(r.result_type == ResultType.CORRECT for r in attempts)
    )
    
    return {
        'total_problems': total_problems,
        'total_attempts': total_attempts,
        'correct_attempts': correct,
        'wrong_attempts': wrong,
        'missing_attempts': missing,
        'problems_with_correct': problems_with_correct,
        'attempt_accuracy': (correct / total_attempts) * 100 if total_attempts > 0 else 0,
        'problem_accuracy': (problems_with_correct / total_problems) * 100 if total_problems > 0 else 0
    }


def main():
    global AIME_DATASET, PROMPT, DEFAULT_MAX_TOKENS, DEFAULT_TIMEOUT_SECS, DEFAULT_PROBLEM_TRIES
    
    parser = argparse.ArgumentParser(description='Process AIME dataset with specified model.')
    parser.add_argument('--base-url', type=str, required=True, help='Base URL for the OpenAI-compatible API')
    parser.add_argument('--model', type=str, required=True, help='Name of the model to test')
    parser.add_argument('--api-key', type=str, required=False, default='none', help='API key for the OpenAI-compatible API (optional)')
    parser.add_argument('--max-tokens', type=int, required=False, default=DEFAULT_MAX_TOKENS, help=f'Maximum number of tokens to generate (default: {DEFAULT_MAX_TOKENS})')
    parser.add_argument('--timeout', type=int, required=False, default=DEFAULT_TIMEOUT_SECS, help=f'Timeout in seconds for each request (default: {DEFAULT_TIMEOUT_SECS})')
    parser.add_argument('--disable-qwen3-thinking', action='store_true', help='Disable Qwen3 thinking mode')
    parser.add_argument('--problem-tries', type=int, required=False, default=DEFAULT_PROBLEM_TRIES, help=f'Number of attempts per problem (default: {DEFAULT_PROBLEM_TRIES})')
    parser.add_argument('-o', '--output', type=str, required=False, default=None, help='Where to write the resulting JSON')
    args = parser.parse_args()

    if not args.output:
        sanitized_model_name = sanitize_filename(args.model)
        args.output = f'{sanitized_model_name}.json'
    else:
        path_dir = os.path.dirname(args.output)
        filename = os.path.basename(args.output)
        sanitized_filename = sanitize_filename(filename)
        args.output = os.path.join(path_dir, sanitized_filename) if path_dir else sanitized_filename
        
    if args.disable_qwen3_thinking and 'qwen3' in args.model.lower():
        PROMPT += '\n\n/no_think'
        Logger.info('main', 'Appending /no_think to prompt for Qwen3')

    aime = load_aime_dataset()
    Logger.info('main', f'Loaded {len(aime)} problems from AIME dataset')
    llm = LLM(args.base_url, args.model, args.api_key)
    results = []

    for id, problem, solution in tqdm(aime, desc='Testing on MATH500', ncols=100, unit='problem'):
        for attempt in range(args.problem_tries):
            llm_solution, llm_response, llm_generated_tokens = ask_llm_math500(
                llm=llm, 
                problem=problem,
                prompt=MATH500_PROMPT,
                max_tokens=args.max_tokens,
                verbose=True,
                timeout=args.timeout
            )

            if llm_solution == None:
                result_type = ResultType.MISSING
                tqdm.write(f'Problem {id}: ❕ Missing (attempt {attempt + 1}/{args.problem_tries})')
            elif llm_solution == solution:
                result_type = ResultType.CORRECT
                tqdm.write(f'Problem {id}: ✅ Correct (attempt {attempt + 1}/{args.problem_tries})')
            else:
                result_type = ResultType.WRONG
                tqdm.write(f'Problem {id}: ❌ Wrong (attempt {attempt + 1}/{args.problem_tries})')
            
            results.append(AIMEResult(
                problem_id=id,
                problem_text=problem,
                response_text=llm_response,
                response_answer=llm_solution,
                expected_answer=solution,
                generated_tokens=llm_generated_tokens,
                result_type=result_type
            ))

    stats = calculate_stats(results)
    metadata = {
        'model_name': args.model,
        'problem_tries': args.problem_tries,
        'stats': stats
    }
    output_data = {
        'metadata': metadata,
        'results': [result.to_dict() for result in results]
    }

    Logger.info('main', f'Saving results to {args.output}')
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)


if __name__ == '__main__':
    main()
