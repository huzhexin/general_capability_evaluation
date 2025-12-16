set -ex
WORK_DIR=result
MODEL=qwen3-32b
TASK_TYPE=mbpp_pro

mkdir -p ${WORK_DIR}/${MODEL}/${TASK_TYPE}/outputs/

python -m eval.run_api \
  --model_name qwen3-32b \
  --dataset $TASK_TYPE \
  --save_path ${WORK_DIR}/${MODEL}/${TASK_TYPE}/outputs/results.jsonl \
  --api_key dummy \
  --base_url http://10.164.148.20:8003/v1