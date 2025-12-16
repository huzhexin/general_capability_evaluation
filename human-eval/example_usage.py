"""
HumanEval 使用示例 - 如何自定义模型进行评估

这个示例展示了如何使用 HumanEval 评估框架来评估自定义的代码生成模型。
"""

from human_eval.data import write_jsonl, read_problems
import openai  # 示例：使用 OpenAI API，你可以替换为任何模型


def generate_one_completion_openai(
    prompt: str, 
    model_name: str = "gpt-3.5-turbo",
    api_base: str = None,
    api_key: str = None
) -> str:
    """
    使用 OpenAI API 生成代码完成（支持自定义 URL）
    
    参数:
        prompt: 代码提示（包含函数签名和文档字符串）
        model_name: 要使用的模型名称（如 "gpt-3.5-turbo", "gpt-4", "code-davinci-002" 等）
        api_base: 自定义 API 端点 URL（如 "https://api.openai.com/v1" 或你的自定义端点）
        api_key: API 密钥（如果不提供，会从环境变量 OPENAI_API_KEY 读取）
    
    返回:
        生成的代码完成（只包含函数体，不包含 prompt）
    """
    # 构建完整的提示
    full_prompt = prompt
    
    # 配置 OpenAI 客户端（支持自定义 URL）
    # 兼容新旧版本的 openai 库
    import os
    
    # 保存原始配置（如果需要恢复）
    original_api_base = getattr(openai, 'api_base', None)
    original_api_key = getattr(openai, 'api_key', None)
    
    try:
        # 设置自定义 API 端点（兼容旧版本）
        if api_base:
            openai.api_base = api_base
        if api_key:
            openai.api_key = api_key
        elif not openai.api_key and os.getenv("OPENAI_API_KEY"):
            openai.api_key = os.getenv("OPENAI_API_KEY")
        
        # 尝试新版本 API (openai >= 1.0)
        if hasattr(openai, 'OpenAI'):
            try:
                client_kwargs = {}
                if api_base:
                    client_kwargs["base_url"] = api_base
                if api_key:
                    client_kwargs["api_key"] = api_key
                elif os.getenv("OPENAI_API_KEY"):
                    client_kwargs["api_key"] = os.getenv("OPENAI_API_KEY")
                
                client = openai.OpenAI(**client_kwargs) if client_kwargs else openai.OpenAI()
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that writes Python code."},
                        {"role": "user", "content": full_prompt}
                    ],
                    temperature=0.2,
                    max_tokens=512,
                )
                completion = response.choices[0].message.content.strip()
            except Exception:
                # 如果新版本 API 失败，回退到旧版本
                response = openai.ChatCompletion.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that writes Python code."},
                        {"role": "user", "content": full_prompt}
                    ],
                    temperature=0.2,
                    max_tokens=512,
                )
                completion = response.choices[0].message.content.strip()
        else:
            # 旧版本 openai (< 1.0)
            response = openai.ChatCompletion.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that writes Python code."},
                    {"role": "user", "content": full_prompt}
                ],
                temperature=0.2,
                max_tokens=512,
            )
            completion = response.choices[0].message.content.strip()
    finally:
        # 恢复原始配置（可选）
        # if original_api_base is not None:
        #     openai.api_base = original_api_base
        # if original_api_key is not None:
        #     openai.api_key = original_api_key
        pass
    
    # 如果返回的是完整函数，需要提取函数体部分
    # 这里假设返回的就是函数体代码
    return completion


def generate_one_completion_custom_api(
    prompt: str,
    api_url: str,
    api_key: str = None,
    headers: dict = None
) -> str:
    """
    使用自定义 API URL 生成代码完成（通过 HTTP 请求）
    
    参数:
        prompt: 代码提示（包含函数签名和文档字符串）
        api_url: 自定义 API 端点 URL（如 "http://localhost:8000/v1/chat/completions"）
        api_key: API 密钥（可选）
        headers: 自定义 HTTP 请求头（可选）
    
    返回:
        生成的代码完成（只包含函数体，不包含 prompt）
    """
    import requests
    
    # 构建请求头
    request_headers = {
        "Content-Type": "application/json"
    }
    if api_key:
        request_headers["Authorization"] = f"Bearer {api_key}"
    if headers:
        request_headers.update(headers)
    
    # 构建请求体（OpenAI 兼容格式）
    payload = {
        "model": "your-model-name",  # 根据你的 API 调整
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that writes Python code."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 512
    }
    
    # 发送请求
    response = requests.post(api_url, json=payload, headers=request_headers)
    response.raise_for_status()
    
    # 解析响应
    result = response.json()
    
    # 提取生成的代码（根据你的 API 响应格式调整）
    # OpenAI 兼容格式：
    if "choices" in result and len(result["choices"]) > 0:
        completion = result["choices"][0]["message"]["content"].strip()
    # 其他格式示例：
    # elif "text" in result:
    #     completion = result["text"].strip()
    # elif "output" in result:
    #     completion = result["output"].strip()
    else:
        raise ValueError(f"无法解析 API 响应: {result}")
    
    return completion


def generate_one_completion_custom(prompt: str) -> str:
    """
    自定义模型生成函数 - 这是你需要实现的部分
    
    你可以在这里调用任何模型 API，例如：
    - Hugging Face Transformers
    - 本地部署的模型
    - 其他云服务 API
    - 自定义 API 端点
    
    参数:
        prompt: 代码提示（包含函数签名和文档字符串）
    
    返回:
        生成的代码完成（只包含函数体，不包含 prompt）
    """
    # 示例：使用 Hugging Face Transformers
    # from transformers import pipeline
    # generator = pipeline("text-generation", model="your-model-name")
    # result = generator(prompt, max_length=512, temperature=0.2)
    # return result[0]["generated_text"]
    
    # 示例：使用本地模型
    # import torch
    # from transformers import AutoTokenizer, AutoModelForCausalLM
    # tokenizer = AutoTokenizer.from_pretrained("your-model-path")
    # model = AutoModelForCausalLM.from_pretrained("your-model-path")
    # inputs = tokenizer(prompt, return_tensors="pt")
    # outputs = model.generate(**inputs, max_length=512, temperature=0.2)
    # return tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 示例：使用其他 API（如 Anthropic Claude, Cohere 等）
    # import anthropic
    # client = anthropic.Anthropic(api_key="your-api-key")
    # message = client.messages.create(
    #     model="claude-3-opus-20240229",
    #     max_tokens=512,
    #     messages=[{"role": "user", "content": prompt}]
    # )
    # return message.content[0].text
    
    raise NotImplementedError("请实现你自己的模型生成函数")


def generate_samples(
    output_file: str = "samples.jsonl",
    num_samples_per_task: int = 1,
    model_generator=None,
    **model_kwargs
):
    """
    生成评估样本
    
    参数:
        output_file: 输出文件路径
        num_samples_per_task: 每个任务生成的样本数量
        model_generator: 模型生成函数（接受 prompt 作为参数）
        **model_kwargs: 传递给模型生成函数的额外参数
    """
    # 读取 HumanEval 问题集
    problems = read_problems()
    
    print(f"读取到 {len(problems)} 个问题")
    print(f"每个问题生成 {num_samples_per_task} 个样本")
    
    # 生成样本
    samples = []
    for task_id, problem in problems.items():
        prompt = problem["prompt"]
        
        for _ in range(num_samples_per_task):
            try:
                # 调用模型生成代码完成
                if model_kwargs:
                    completion = model_generator(prompt, **model_kwargs)
                else:
                    completion = model_generator(prompt)
                
                samples.append({
                    "task_id": task_id,
                    "completion": completion
                })
                
                print(f"✓ 完成 {task_id}")
                
            except Exception as e:
                print(f"✗ 错误 {task_id}: {e}")
                # 即使出错也添加一个空完成，以保持一致性
                samples.append({
                    "task_id": task_id,
                    "completion": ""
                })
    
    # 保存样本
    write_jsonl(output_file, samples)
    print(f"\n样本已保存到: {output_file}")
    print(f"总共生成了 {len(samples)} 个样本")


if __name__ == "__main__":
    # ============================================
    # 使用示例 1: 使用 OpenAI API（标准端点）
    # ============================================
    # 注意：需要设置 OPENAI_API_KEY 环境变量
    # import os
    # os.environ["OPENAI_API_KEY"] = "your-api-key"
    # 
    # generate_samples(
    #     output_file="samples_openai.jsonl",
    #     num_samples_per_task=1,
    #     model_generator=generate_one_completion_openai,
    #     model_name="gpt-3.5-turbo"  # 可以改为 "gpt-4", "code-davinci-002" 等
    # )
    
    # ============================================
    # 使用示例 2: 使用自定义 URL（OpenAI 兼容 API）
    # ============================================
    # 例如：使用本地部署的模型服务、代理服务、或其他 OpenAI 兼容的 API
    import os
    os.environ["OPENAI_API_KEY"] = "dummy"
    
    generate_samples(
        output_file="samples_custom_url.jsonl",
        num_samples_per_task=1,
        model_generator=generate_one_completion_openai,
        model_name="qwen3-32b",
        api_base="http://10.164.148.20:8003/v1",  # 自定义 API 端点
        api_key="dummy"  # 可选，也可以从环境变量读取
    )
    
    # ============================================
    # 使用示例 3: 使用自定义 API URL（HTTP 请求）
    # ============================================
    # 适用于任何 HTTP API 端点，不限于 OpenAI 格式
    # generate_samples(
    #     output_file="samples_custom_api.jsonl",
    #     num_samples_per_task=1,
    #     model_generator=generate_one_completion_custom_api,
    #     api_url="http://localhost:8000/v1/chat/completions",  # 你的 API 端点
    #     api_key="your-api-key",  # 可选
    #     headers={"X-Custom-Header": "value"}  # 可选的自定义请求头
    # )
    
    # ============================================
    # 使用示例 4: 使用自定义模型（本地或其他）
    # ============================================
    # generate_samples(
    #     output_file="samples_custom.jsonl",
    #     num_samples_per_task=1,
    #     model_generator=generate_one_completion_custom
    # )
    
    # ============================================
    # 使用示例 5: 快速测试（只生成前几个问题）
    # ============================================
    # problems = read_problems()
    # test_problems = dict(list(problems.items())[:3])  # 只测试前3个问题
    # 
    # samples = []
    # for task_id, problem in test_problems.items():
    #     completion = generate_one_completion_custom(problem["prompt"])
    #     samples.append({"task_id": task_id, "completion": completion})
    # 
    # write_jsonl("test_samples.jsonl", samples)
    
    print("""
    使用说明：
    1. 实现 generate_one_completion_custom() 函数，或使用 generate_one_completion_openai()
    2. 支持自定义 URL：
       - 使用 api_base 参数指定自定义 OpenAI 兼容 API 端点
       - 使用 generate_one_completion_custom_api() 通过 HTTP 请求调用任何 API
    3. 取消注释上面的示例代码并运行
    4. 生成样本后，运行评估：
       $ evaluate_functional_correctness samples.jsonl
    
    自定义 URL 示例：
    - 本地部署：http://localhost:8000/v1
    - 代理服务：https://api-proxy.example.com/v1
    - 其他服务：https://your-api.com/chat/completions
    """)

