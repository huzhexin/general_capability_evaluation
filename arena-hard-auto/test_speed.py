import json
import time
import requests

# 读取第一个问题
with open('data/arena-hard-v2.0/question.jsonl', 'r') as f:
    question = json.loads(f.readline())

# 准备请求
data = {
    'model': 'qwen3-32b',
    'messages': [{'role': 'user', 'content': question['prompt']}],
    'max_tokens': 500,  # 先测试 500 tokens
    'temperature': 0.0
}

print('Sending request...')
start = time.time()
response = requests.post('http://10.164.148.20:8003/v1/chat/completions', json=data, timeout=300)
elapsed = time.time() - start

result = response.json()
tokens = result['usage']['completion_tokens']
print(f'Generated {tokens} tokens in {elapsed:.2f} seconds')
print(f'Speed: {tokens/elapsed:.2f} tokens/sec')
print(f'Estimated time for 8196 tokens: {8196/(tokens/elapsed):.2f} seconds ({8196/(tokens/elapsed)/60:.2f} minutes)')
