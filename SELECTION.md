# SELECTION

**SLUG: `gralora`**

- Paper: GraLoRA: Granular Low-Rank Adaptation for Parameter-Efficient Fine-Tuning, https://arxiv.org/abs/2505.20355 (v2 read)
- Code: https://github.com/SqueezeBits/GraLoRA @ `853e7c9b0d5c7eaa01767566ab53c14ef5479c5a`

## Candidates

| # | Experiment (paper) | Model / dataset | Script in repo | Paper hardware / time | Est. on one v5e-1 | Fits 16 GB | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | Commonsense reasoning (Table 3) | Qwen2.5-1.5B / commonsense_170k, 2 epochs | yes (train + eval) | 2x H100 80G, time not reported | about 3-4 h (estimate, not measured) | yes, with gradient accumulation | **chosen** |
| 2 | Commonsense reasoning (Table 3) | Qwen2.5-7B / commonsense_170k | yes | 2x H100 80G | > 12 h | weights alone 15 GB: no | rejected |
| 3 | Commonsense reasoning (Table 3) | LLaMA3.1-70B | yes | 8x A100 80G | - | no | rejected |
| 4 | Code generation (Table 2, headline +8.5% Pass@1) | LLaMA3.1-8B / Magicoder-110K | yes | 4x A100 80G, 6.7-7.7 h | days | no (16 GB weights); gated model | rejected |
| 5 | Mathematical reasoning (Table 4) | Qwen2.5-1.5B / MetaMathQA, 4 epochs | no | 4x H100 80G, 6.2-6.6 h | > 20 h | yes | rejected |
| 6 | GLUE (Table 7) | RoBERTa-base | no | 1x H100 | short | yes | rejected: no script or config |
| 7 | Image generation (Table 8) | SDXL / Naruto-BLIP | no | 1x H100 | - | tight | rejected: no script or config |

## Chosen experiment

GraLoRA (r=64, alpha=128, k=4) on Qwen2.5-1.5B, trained for 2 epochs on commonsense_170k and evaluated
with the repository's `commonsense_evaluate.py`. It supports the headline claim (GraLoRA beats LoRA at
equal parameter count; Table 3: average 79.8 vs 78.7), the repository ships both scripts, all assets are
public and ungated, and it is the only scripted experiment whose model fits a v5e-1.

**Evaluation scope.** The repository's eval script runs one independent process per task with batch size 1
and 4 beams. The eight tasks have about 22,400 test examples, which would take longer than the training.
The chosen sub-experiment therefore covers two complete test sets: **ARC-Challenge**, one of the largest
GraLoRA-over-LoRA gains of this model in Table 3 (77.5 vs 75.2), and **OpenBookQA** (84.4 vs 83.4).
The other six tasks are out of scope and no claim is made about them. This is a scope reduction with
respect to the 8-task average of Table 3.

### Exact commands

From `scripts/train/llm.qwen-2_5-1_5b+data.commonsense.sh`, `METHOD=gralora`:

```bash
torchrun --nnodes 1 --nproc_per_node 1 finetune_commonsense.py \
  --base_model Qwen/Qwen2.5-1.5B --output_dir $OUT \
  --lora_r 64 --lora_alpha 128 --rasa_k 8 --gralora_k 4 \
  --data_name zwhe99/commonsense_170k --data_dir ./data \
  --batch_size 192 --micro_batch_size 8 --num_train_epochs 2 \
  --learning_rate 2e-4 --warmup_ratio 0.1 --save_strategy epoch --bf16 --gc --cutoff_len 256 \
  --deepspeed scripts/config/deepspeed/deepspeed_config_zero2_lion.json \
  --use_gralora --use_lion --lr_scheduler_type cosine \
  --use_wandb --wandb_project COMMONSENCE_SFT_QWEN-2_5-1_5B --wandb_run_name $NAME
```

From `scripts/eval/llm.qwen-2_5-1_5b+data.commonsense.sh`, for `ARC-Challenge` and `openbookqa`:

```bash
python commonsense_evaluate.py --base_model Qwen/Qwen2.5-1.5B --peft_model $OUT --dataset $TASK --bf16
```

Hyperparameters: Lion (betas 0.9/0.95), lr 2e-4, cosine with 10% warm-up, weight decay 0, clipping 1.0
(Trainer default), dropout 0.05, global batch 192, 2 epochs, bf16, seed 42 (script default),
eval: batch size 1, 4 beams, max 32 new tokens.

### Differences from the script, the same on GPU and TPU

| Script | Here | Reason |
|---|---|---|
| 2 processes x micro-batch 96 | 1 process, micro-batch 8, 24 accumulation steps | One device. By calculation (not by a test run), the logits of a 96x256 micro-batch need 96 x 256 x 151,936 x (2+4) bytes = 22 GB before the backward pass, more than the L4 (24 GB) has left or the TPU has. The global batch stays 192. The mean loss is taken per micro-batch, so the partition is identical on both machines. |
| W&B online | `WANDB_MODE=offline` | No account or key is used. |

### Note added before the first TPU training step: the effective optimizer is AdamW

The command passes `--use_lion`, but the DeepSpeed config offloads the optimizer to the CPU. In that case
accelerate 0.33.0 (the pinned version) replaces the script's optimizer with
`DeepSpeedCPUAdam(optimizer.param_groups)` (`Accelerator._prepare_deepspeed`). The original command therefore
trains with AdamW (lr 2e-4, betas 0.9/0.95 taken from the Lion parameter group, eps 1e-8, weight decay 0).
The paper's Table 9 lists LionW. The GPU reference runs the unmodified original, so the TPU version reproduces
AdamW. The hyperparameters and the criteria below do not change.

### Note added after attempt 3: the effective learning rate is constant

`LionTrainer.create_optimizer` always builds a new optimizer, and Trainer calls it twice when DeepSpeed is on. The
scheduler stays attached to the first optimizer, so the one that trains keeps lr 2e-4. The warm-up and the cosine
decay of the command appear in the logs but are not applied. The TPU version reproduces this. The criteria below do
not change.

## Consistency criteria (A.3)

Reference: one GPU full run of the original code, seed 42. Fixed before the first TPU run.

| Metric | Threshold on TPU vs GPU | Justification |
|---|---|---|
| ARC-Challenge accuracy (n=1,172) | abs. difference <= 2.3 points | The GraLoRA-LoRA gap on this task in Table 3 (77.5 - 75.2). A larger device effect could blur the paper's comparison. The sampling standard error at 77.5% is 1.2 points. |
| OpenBookQA accuracy (n=500) | abs. difference <= 3.2 points | Two sampling standard errors at the 84.4% of Table 3 (SE 1.62). The paper's gap here (1.0) is below what 500 examples can resolve, so it cannot serve as a threshold. |
| Training loss, mean over the last 10% of steps | relative difference <= 2% | Data order is identical; only dropout masks and floating-point rounding differ. |
| Training loss, whole run: mean over consecutive 50-step windows of the abs. relative difference | <= 3% | Checks the trajectory and not only its end. |

All four must hold. The paper reports single runs without variance, so thresholds come from its reported
gaps and from binomial sampling error. The full test sets are used.

**Smoke check** (looser). Caps: `--max_steps 50` (includes the end-of-epoch checkpoint), then evaluation on
the first 40 examples of each task. Required: loss at step 1 within 2% relative; mean loss of steps 41-50
within 3% relative; pooled accuracy on the 80 examples within 10 points.

## Permission decisions

None needed: model and datasets are public and ungated.
