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
