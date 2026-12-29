# MIGRATION LOG

## Machines (checked with `describe` before first use)

| Role | Name | Zone | Accelerator | Runtime image |
|---|---|---|---|---|
| TPU_VM | issta-v5e1 | us-south1-a | v5litepod-1, topology 1x1 (one v5e chip) | v2-alpha-tpuv5-lite, Ubuntu 22.04, 24 vCPU, 47 GB RAM |
| GPU_VM | issta-g2 | us-east4-a | g2-standard-8, 1x NVIDIA L4 (24 GB) | Deep Learning VM, Ubuntu 22.04, driver 580.196.07 |
