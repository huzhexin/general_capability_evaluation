# Quick Reference Card

## Quick Start (3 Steps)

### Step 1: Enter the project directory
```bash
cd baselines
```

### Step 2: Add a model
```bash
# OpenAI model
python model_manager.py add-model gpt-4 openai sk-your-key

# Local model (LM Studio)
python model_manager.py add-model local openai sk-dummy \
  --base-url http://localhost:8000/v1 --model-id gpt-3.5-turbo

# Anthropic model
python model_manager.py add-model claude anthropic sk-ant-key
```

### Step 3: Run evaluation
```bash
python model_manager.py test-model gpt-4 ../dataset/gpqa_main.csv \
  --prompt-type zero_shot --max-examples 10
```

---

## Common Commands

### Model Management

| Operation | Command |
|-----------|---------|
| Add model | `python model_manager.py add-model <name> <type> <key>` |
| List models | `python model_manager.py list-models` |
| Remove model | `python model_manager.py remove-model <name>` |
| Export config | `python model_manager.py export-config <file>` |
| Import config | `python model_manager.py import-config <file>` |

### Evaluation

| Operation | Command |
|-----------|---------|
| Basic evaluation | `python model_manager.py test-model <name> <data>` |
| Limit examples | `--max-examples 10` |
| Select prompt type | `--prompt-type zero_shot` |
| Verbose output | `--verbose` |

### Interactive Operations

| Method | Command |
|--------|---------|
| Python interactive | `python interactive_setup.py` |
| Shell interactive | `bash quick_start.sh` |

---

## API Types

| Type | Purpose | Examples |
|------|---------|----------|
| `openai` | OpenAI or compatible API | GPT-4, LM Studio, Ollama |
| `anthropic` | Anthropic Claude | Claude 2, Claude 3 |
| `custom` | Custom API | Internal API |

---

## Prompt Types

| Type | Description |
|------|-------------|
| `zero_shot` | Zero-shot (recommended for beginners) |
| `5_shot` | Five-shot |
| `chain_of_thought` | Chain of thought |
| `zero_shot_chain_of_thought` | Zero-shot chain of thought |
| `self_consistency` | Self-consistency sampling |

---

## Common Scenarios

### Scenario 1: Test local model

```bash
# 1. Start LM Studio (http://localhost:8000)
# 2. Add model
python model_manager.py add-model llama openai sk-dummy \
  --base-url http://localhost:8000/v1 --model-id llama2

# 3. Test
python model_manager.py test-model llama ../dataset/gpqa_main.csv \
  --max-examples 50
```

### Scenario 2: Compare multiple models

```bash
# Add models
python model_manager.py add-model gpt-4 openai sk-key1
python model_manager.py add-model claude anthropic sk-key2

# Test
for model in gpt-4 claude; do
  python model_manager.py test-model $model ../dataset/gpqa_main.csv \
    --max-examples 10
done
```

### Scenario 3: Backup and restore

```bash
# Backup
python model_manager.py export-config backup.json

# Restore
python model_manager.py import-config backup.json
```

---

## Configuration File Locations

- **Config file**: `baselines/model_configs.json`
- **Example config**: `baselines/example_model_configs.json`
- **Logs**: `baselines/logs/`
- **Cache**: `baselines/cache_*.pkl`

---

## Environment Variables

```bash
# Set OpenAI API Key
export OPENAI_API_KEY="sk-..."

# Set Anthropic API Key
export ANTHROPIC_API_KEY="sk-ant-..."

# Set Bing Search Key (optional, for retrieval augmentation)
export BING_SEARCH_V7_SUBSCRIPTION_KEY="..."
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Model not found | Check with `python model_manager.py list-models` |
| API connection failed | Verify API Key and Base URL |
| Missing API Key | Set environment variables or add custom model |
| Local model cannot connect | Ensure service is running (e.g., LM Studio) |

---

## Using in Python

```python
from model_config import get_config_manager
from run_baseline import AnswerPredictor

# Get config manager
manager = get_config_manager()

# Add model
manager.add_model('my-model', 'openai', 'sk-xxx',
                  base_url='http://localhost:8000/v1',
                  model_id='gpt-3.5-turbo')

# List models
print(manager.list_models())

# Run evaluation
predictor = AnswerPredictor(
    data_filename='../dataset/gpqa_main.csv',
    model_name='my-model',
    prompt_type='zero_shot',
    max_examples=10
)
predictor.main()
```

---

## Getting Help

```bash
# View all commands
python model_manager.py --help

# View specific command help
python model_manager.py add-model --help
python model_manager.py test-model --help

# Interactive help
python interactive_setup.py
```

---

## Documentation

- **Detailed guide**: `../CUSTOM_MODEL_GUIDE.md`
- **Implementation summary**: `../IMPLEMENTATION_SUMMARY.md`
- **Quick reference**: `../QUICK_REFERENCE.md` (this file)
- **README**: `README_CUSTOM_MODELS.md`

---

## Tips

💡 **Beginner recommendation**: Start with `python interactive_setup.py`

💡 **Quick test**: Use `--max-examples 5` to quickly verify configuration

💡 **Batch operations**: Use `export-config` and `import-config` to manage configurations

💡 **Local development**: Use LM Studio or Ollama to test models locally

---

## Version Information

- **Project**: GPQA
- **Feature**: Custom model configuration system
- **Status**: ✅ Complete and tested
- **Compatibility**: ✅ Backward compatible
