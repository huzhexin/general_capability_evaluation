#!/bin/bash

# Quick Start Script for Custom Model Configuration and Evaluation

set -e

echo "=========================================="
echo "GPQA Custom Model Manager - Quick Start"
echo "=========================================="
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed."
    exit 1
fi

# Check if model_manager.py exists
if [ ! -f "model_manager.py" ]; then
    echo "Error: model_manager.py not found. Please run this script from the baselines directory."
    exit 1
fi

# Display menu
show_menu() {
    echo ""
    echo "Choose an action:"
    echo "1. Add a new model"
    echo "2. List all models"
    echo "3. Test a model"
    echo "4. Remove a model"
    echo "5. Export configurations"
    echo "6. Import configurations"
    echo "7. Exit"
    echo ""
}

# Add model function
add_model() {
    echo ""
    echo "--- Add New Model ---"
    read -p "Enter model name: " model_name

    echo "Select API type:"
    echo "1. openai (OpenAI or compatible)"
    echo "2. anthropic (Anthropic Claude)"
    echo "3. custom"
    read -p "Enter choice (1-3): " api_choice

    case $api_choice in
        1) api_type="openai" ;;
        2) api_type="anthropic" ;;
        3) api_type="custom" ;;
        *) echo "Invalid choice"; return ;;
    esac

    read -p "Enter API key: " api_key
    read -p "Enter base URL (optional, press Enter to skip): " base_url
    read -p "Enter model ID (optional, defaults to model name): " model_id

    cmd="python3 model_manager.py add-model $model_name $api_type $api_key"

    if [ -n "$base_url" ]; then
        cmd="$cmd --base-url $base_url"
    fi

    if [ -n "$model_id" ]; then
        cmd="$cmd --model-id $model_id"
    fi

    eval $cmd
}

# List models function
list_models() {
    echo ""
    python3 model_manager.py list-models
}

# Test model function
test_model() {
    echo ""
    echo "--- Test Model ---"

    # First list available models
    echo "Available models:"
    python3 model_manager.py list-models | grep "Name:" | awk '{print $2}'

    read -p "Enter model name to test: " model_name
    read -p "Enter data file path (e.g., ../dataset/gpqa_main.csv): " data_file

    if [ ! -f "$data_file" ]; then
        echo "Error: Data file not found: $data_file"
        return
    fi

    echo "Select prompt type:"
    echo "1. zero_shot"
    echo "2. 5_shot"
    echo "3. zero_shot_chain_of_thought"
    echo "4. chain_of_thought"
    echo "5. self_consistency"
    read -p "Enter choice (1-5): " prompt_choice

    case $prompt_choice in
        1) prompt_type="zero_shot" ;;
        2) prompt_type="5_shot" ;;
        3) prompt_type="zero_shot_chain_of_thought" ;;
        4) prompt_type="chain_of_thought" ;;
        5) prompt_type="self_consistency" ;;
        *) echo "Invalid choice"; return ;;
    esac

    read -p "Enter max examples (optional, press Enter for all): " max_examples
    read -p "Enable verbose output? (y/n): " verbose

    cmd="python3 model_manager.py test-model $model_name $data_file --prompt-type $prompt_type"

    if [ -n "$max_examples" ]; then
        cmd="$cmd --max-examples $max_examples"
    fi

    if [ "$verbose" = "y" ] || [ "$verbose" = "Y" ]; then
        cmd="$cmd --verbose"
    fi

    echo ""
    echo "Starting evaluation..."
    echo "Command: $cmd"
    echo ""

    eval $cmd
}

# Remove model function
remove_model() {
    echo ""
    echo "--- Remove Model ---"

    echo "Available models:"
    python3 model_manager.py list-models | grep "Name:" | awk '{print $2}'

    read -p "Enter model name to remove: " model_name
    read -p "Are you sure? (y/n): " confirm

    if [ "$confirm" = "y" ] || [ "$confirm" = "Y" ]; then
        python3 model_manager.py remove-model $model_name
    else
        echo "Cancelled."
    fi
}

# Export config function
export_config() {
    echo ""
    echo "--- Export Configuration ---"
    read -p "Enter output file path (default: model_configs_backup.json): " output_path
    output_path=${output_path:-model_configs_backup.json}

    python3 model_manager.py export-config $output_path
}

# Import config function
import_config() {
    echo ""
    echo "--- Import Configuration ---"
    read -p "Enter input file path: " input_path

    if [ ! -f "$input_path" ]; then
        echo "Error: File not found: $input_path"
        return
    fi

    python3 model_manager.py import-config $input_path
}

# Main loop
while true; do
    show_menu
    read -p "Enter your choice (1-7): " choice

    case $choice in
        1) add_model ;;
        2) list_models ;;
        3) test_model ;;
        4) remove_model ;;
        5) export_config ;;
        6) import_config ;;
        7) echo "Goodbye!"; exit 0 ;;
        *) echo "Invalid choice. Please try again." ;;
    esac
done
