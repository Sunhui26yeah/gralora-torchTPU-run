# MIGRATION LOG

## Machines (checked with `describe` before first use)

| Role | Name | Zone | Accelerator | Runtime image |
|---|---|---|---|---|
| TPU_VM | issta-v5e1 | us-south1-a | v5litepod-1, topology 1x1 (one v5e chip) | v2-alpha-tpuv5-lite, Ubuntu 22.04, 24 vCPU, 47 GB RAM |
| GPU_VM | issta-g2 | us-east4-a | g2-standard-8, 1x NVIDIA L4 (24 GB) | Deep Learning VM, Ubuntu 22.04, driver 580.196.07 |

## Decisions by the user

| UTC | Question | Decision |
|---|---|---|
| 2026-12-29, email sent 22:38, answered in the session about 23:00 | The GPU full run would take about 11.4 h (about $9.7), above the 5 h limit | Approved, together with the TPU runs |

## Attempts

| Attempt | Type | Outcome | Issue | PR |
|---|---|---|---|---|
| 0 | setup | failed: torch 2.16.0 does not match torch_tpu 0.3.0 | #7 | - |
| 1 | smoke | failed: the original command needs DeepSpeed | #11 | #8 |
| 2 | smoke | silent failure: attention at padding positions differs, gradients 17 times too large | #17 | #16 |
| 3 | smoke | silent failure: learning-rate schedule applied, which the original run does not do | #21 | #20 |
| 4 | smoke | passed | - | #23 |
| 5 | full | stopped after 10 s: started from the wrong commit | #26 | #24 (closed) |
| 6 | full | **passed, all of Part A holds** | - | #27 |

## Differences from the plan

- The GPU VM was shut down from inside (`sudo shutdown -h now`) at 10:16:27 UTC on 2026-12-30, because the gcloud login had expired (#38).
- Warnings in the run logs were first recorded on 2026-12-30, after attempt 6, and not when they were printed (#30 to #37).
- No dataset of an earlier project was deleted. On the GPU VM, apt packages were installed: python3.10-venv, python3-dev, build-essential.

## Final state

- **Final code:** merge commit `94b597d` on `main` (attempt 6 ran commit `e955add`, which has the same code). Later commits only add records.
- **Part A holds: yes.**

| Part | Holds | Evidence |
|---|---|---|
| A.1 Completes | yes | Exit code 0, 1,774 of 1,774 steps, adapter saved, both test sets evaluated (`trace/attempt-6/run.log`) |
| A.2 Unchanged experiment | yes | Same hyperparameters, global batch 192, 2 epochs, test sets, seed 42 and bf16. Changes shared by both hosts are listed in `SELECTION.md` |
| A.3 Consistent with the GPU | yes | All four criteria pass (table below, `trace/attempt-6/meta.json`) |

| Metric | TPU | GPU | Difference | Threshold | Pass |
|---|---|---|---|---|---|
| ARC-Challenge accuracy | 78.24% | 76.96% | +1.28 points | 2.3 points | yes |
| OpenBookQA accuracy | 83.00% | 83.20% | -0.20 points | 3.2 points | yes |
| Training loss, last 10% of steps | 0.9606 | 0.9601 | +0.05% | 2% | yes |
| Training loss, 50-step windows, mean abs. difference | - | - | 0.04% | 3% | yes |

- **First completed on the TPU:** attempt 2 (smoke).
- **First met the full-run criteria:** attempt 6, the only full run that finished. Attempts 2 and 3 passed the looser smoke check although they contained faults; attempt 4 is the first smoke run without a known fault.
- **Wall time of the final TPU full run:** 11,024 s (3 h 3 min 44 s)
- **Wall time of the GPU full run:** 40,095 s (11 h 8 min 15 s)
- **Total wall time over all seven attempts, setup included:** 14,287 s (3 h 58 min 7 s)
