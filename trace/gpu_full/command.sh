#!/bin/bash
# Usage: run_gpu.sh smoke|full   Runs the ORIGINAL code (cwd: upstream clone). Caps are passed on the command line / as a truncated test file.
TYPE=$1
set -o pipefail
cd ~/gralora/GraLoRA; . ~/gralora/venv/bin/activate
export DS_SKIP_CUDA_CHECK=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 MASTER_ADDR=localhost MASTER_PORT=29501
OUT=$HOME/gralora/runs/$TYPE/out; mkdir -p $OUT
CAP=""; EVALDIR=$PWD
if [ $TYPE = smoke ]; then
  CAP="--max_steps 50"; EVALDIR=$HOME/gralora/smoke_cwd
  for t in ARC-Challenge openbookqa; do mkdir -p $EVALDIR/data/$t; python -c "import json,sys;json.dump(json.load(open(sys.argv[1]))[:40],open(sys.argv[2],'w'))" data/$t/test.json $EVALDIR/data/$t/test.json; done
fi
CODE=$PWD
echo "### TRAIN_START $(date -u +%FT%TZ)"
torchrun --nnodes 1 --nproc_per_node 1 $CODE/finetune_commonsense.py \
  --base_model Qwen/Qwen2.5-1.5B --output_dir $OUT \
  --lora_r 64 --lora_alpha 128 --rasa_k 8 --gralora_k 4 \
  --data_name zwhe99/commonsense_170k --data_dir $CODE/data \
  --batch_size 192 --micro_batch_size 8 --num_train_epochs 2 \
  --learning_rate 2e-4 --warmup_ratio 0.1 --save_strategy epoch --bf16 --gc --cutoff_len 256 \
  --deepspeed $CODE/scripts/config/deepspeed/deepspeed_config_zero2_lion.json \
  --use_gralora --use_lion --lr_scheduler_type cosine \
  --use_wandb --wandb_project COMMONSENCE_SFT_QWEN-2_5-1_5B --wandb_run_name gralora_gpu_$TYPE $CAP || { X=$?; echo "### TRAIN_FAILED $X $(date -u +%FT%TZ)"; exit $X; }
echo "### TRAIN_END $(date -u +%FT%TZ)"
cd $EVALDIR
for t in ARC-Challenge openbookqa; do
  echo "### EVAL_START $t $(date -u +%FT%TZ)"
  python $CODE/commonsense_evaluate.py --base_model Qwen/Qwen2.5-1.5B --peft_model $OUT --dataset $t --bf16 2>&1 | tee $OUT/$t.txt || { X=$?; echo "### EVAL_FAILED $t $X $(date -u +%FT%TZ)"; exit $X; }
  echo "### EVAL_END $t $(date -u +%FT%TZ)"
done
echo "### ALL_DONE $(date -u +%FT%TZ)"
