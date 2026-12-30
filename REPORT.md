# Report: GraLoRA on a TPU v5e with TorchTPU

**The migration succeeded.** The chosen experiment runs to the end on one TPU v5e chip with `torch_tpu` 0.3.0, and its results agree with a GPU run of the original code on all four criteria that were fixed before the first TPU run.

- Wall time of the final successful TPU full run: **11,024 s (3 h 3 min 44 s)**
- Wall time of the GPU full run (original code, one NVIDIA L4): **40,095 s (11 h 8 min 15 s)**

Both are measured from process launch to exit, for training and evaluation together. Performance was not a goal. The two times compare one TPU v5e chip with one L4 running different software, with the same micro-batch size of 8.

## Experiment

GraLoRA (r=64, alpha=128, k=4) on Qwen2.5-1.5B, trained for 2 epochs (1,774 steps) on commonsense_170k with global batch 192, bf16 and seed 42. It is then evaluated on the full ARC-Challenge (1,172 examples) and OpenBookQA (500 examples) test sets with 4 beams. This is one row of Table 3 in the [paper](https://arxiv.org/abs/2505.20355). The choice, the exact commands and the criteria are in [SELECTION.md](SELECTION.md).

## Comparison of the TPU and GPU full runs

| Metric | TPU | GPU | Difference | Threshold | Pass | Reason for the threshold |
|---|---|---|---|---|---|---|
| ARC-Challenge accuracy | 78.24% (917) | 76.96% (902) | +1.28 points | 2.3 points | yes | Gap between GraLoRA and LoRA in Table 3 (77.5 vs 75.2) |
| OpenBookQA accuracy | 83.00% (415) | 83.20% (416) | -0.20 points | 3.2 points | yes | Two sampling standard errors at the 84.4% of Table 3 |
| Training loss, mean of the last 10% of steps | 0.9606 | 0.9601 | +0.05% | 2% | yes | Same data order; only dropout masks and rounding differ |
| Training loss, mean abs. relative difference over 50-step windows | - | - | 0.04% | 3% | yes | Checks the whole trajectory |

For reference, Table 3 reports 77.5 (ARC-Challenge) and 84.4 (OpenBookQA) for this model and method.

The loss and accuracy curves are in [curves.pdf](curves.pdf).

## What to know before using these results

1. **The original command does not train as the paper describes.** This is true of the unmodified code on the GPU, and the TPU version reproduces it.
   - The optimizer is AdamW, not Lion. With the shipped DeepSpeed config, accelerate 0.33 replaces the script's optimizer with `DeepSpeedCPUAdam`.
   - The learning rate is a constant 2e-4. The warm-up and cosine decay appear in the logs but are not applied, because the scheduler is attached to an optimizer that does not train.
2. **Two of the eight tasks of Table 3 were evaluated.** Nothing is claimed about the other six, about the paper's average, or about GraLoRA against LoRA, which was not run.
3. **The micro-batch is 8 with 24 accumulation steps on both machines.** The original uses two processes with 96 each. The global batch is the same.
4. **There is one run per machine.** Run-to-run variation was not measured.
5. **The smoke check was too loose.** Attempts 2 and 3 passed it although each had a real fault. The faults were found by comparing gradient norms and single steps with the GPU log. The check itself was not changed.

## Attempts

| Attempt | Type | Outcome | Issue | PR |
|---|---|---|---|---|
| 0 | setup | failed: torch 2.16.0 does not match torch_tpu 0.3.0 | #7 | - |
| 1 | smoke | failed: the original command needs DeepSpeed | #11 | #8 |
| 2 | smoke | silent failure: gradients 17 times too large, caused by attention at padding positions | #17 | #16 |
| 3 | smoke | silent failure: the learning-rate schedule was applied, unlike in the original run | #21 | #20 |
| 4 | smoke | passed | - | #23 |
| 5 | full | stopped after 10 s: launched from a commit without the last fix | #26 | #24 (closed) |
| 6 | full | **passed** | - | #27 |

## Code changes

Six files, 333 lines added and 7 deleted; two original files were modified and four are new. See [final_vs_original.diff](final_vs_original.diff).

| Commit | Change | Trigger |
|---|---|---|
| `e425bce` | `scripts/tpu/run_tpu.sh`: launcher | the shipped scripts have fixed paths and loop over all methods |
| `2055634` | `utils/tpu_utils.py`: trainer and AdamW that reproduce DeepSpeed's numerics | #10, DeepSpeed is not available |
| `b164370` | `finetune_commonsense.py`: TPU device and TPU trainer | #10 |
| `450687a` | no autocast on the TPU, because the original model is plain bf16 | #11 |
| `15e27c7` | pad batches to multiples of 64 | #11, one compilation takes about 210 s |
| `a9dde30` | skip the original `torch.compile` wrapper | #11 |
| `0cf2721` | `utils/tpu_generate.py`: beam search with fixed tensor shapes | #11 |
| `ea83e8f` | `commonsense_evaluate.py`: TPU device, highest matmul precision | #11 |
| `b868794` | start with `python` instead of `torchrun` | #11 |
| `0c9db2d` | keep compiled programs on disk | #11 |
| `5b8774c` | `utils/tpu_attention.py`: numerics of FlashAttention 2 (zero output at padding positions, fp32 scores) | #17, gradient norm 119.2 vs 6.90 |
| `ed250cb` | constant learning rate, as in the original run | #21, loss at step 2 of 2.910 vs 2.354 |

## Errors and warnings

29 distinct entries (20 errors, 9 warnings) with 56 occurrences. Full list with outputs: [trace/errors.jsonl](trace/errors.jsonl) and [trace/errors/](trace/errors/).

| | Distinct | Occurrences |
|---|---|---|
| Cause: env | 9 | 17 |
| Cause: portability | 4 | 17 |
| Cause: tooling | 10 | 10 |
| Cause: other | 1 | 6 |
| Cause: infra | 4 | 4 |
| Cause: numerics | 1 | 2 |
| Host: gpu | 10 | 24 |
| Host: tpu | 10 | 23 |
| Host: local | 9 | 9 |
| Phase: migration | 16 | 35 |
| Phase: selection-setup | 12 | 20 |
| Phase: reporting | 1 | 1 |

A distinct entry is counted under the host and phase of its first record.

| ID | Issue | Host | What happened | How it was resolved |
|---|---|---|---|---|
| E1 | #1 | local | ERROR: (gcloud.compute.instances) Invalid choice: 'ssh'. | Changed the helper to call gcloud compute ssh; the GPU VM is reachable. |
| E2 | #2 | local | ssh: connect to host [ip] port 22: Connection refused | succeeded on retry (gcloud's built-in retry a few seconds later) |
| E3 | #3 | gpu | The virtual environment was not created successfully because ensurepip is not available. | sudo apt-get install python3.10-venv python3-dev build-essential, then re-ran the setup script |
| E4 | #4 | gpu | E: Package 'build-essential' has no installation candidate | Ran sudo apt-get update before apt-get install; the setup script was started again. |
| E5 | #5 | tpu | torch-tpu 0.3.0 requires numpy>=2, but you have numpy 1.26.4 which is incompatible. | Used numpy>=2,&lt;2.4 and datasets 2.21.0 on the TPU VM (second setup, trace/setup.log). |
| E6 | #6 | tpu | ImportError: libpywrap_2_15_0_common.so: undefined symbol: _ZNK4c10d4Work16getCompletionKeyEv | Pinned torch==2.15.0 next to torch_tpu==0.3.0 on the TPU VM (second setup, trace/setup.log). |
| E7 | #9 | tpu | ReadTimeoutError(HTTPSConnectionPool(host='us.gcp.cdn.hf.co', port=443): Read timed out. (read timeout=10)) | succeeded on retry (the client's built-in retry); 170,420 rows present |
| E8 | #10 | tpu | ImportError: DeepSpeed is not available => install it using pip3 install deepspeed or build it from source | The TPU path of finetune_commonsense.py ignores the --deepspeed argument (merged with PR #16). |
| E9 | #12 | gpu | deepspeed.ops.op_builder.builder.CUDAMismatchException: >- DeepSpeed Op Builder: Installed CUDA version 12.9 does not match the ve | Set DS_SKIP_CUDA_CHECK=1 in the GPU launcher (environment variable only, the original code is unmodified) and started the GPU smoke run again. |
| E10 | #13 | tpu | *** SIGTERM received by PID 3806 (TID 3806) on cpu 12, si_code=0, from PID 3804; stack trace: *** | Ran the probe detached without a time limit, and enabled the persistent compilation cache (TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT). |
| E11 | #14 | gpu | ssh exited with status 255 without output | Ran the remaining commands from a script file on the VM; no pkill -f over ssh. |
| E12 | #15 | gpu | torch.distributed.DistNetworkError: The server socket has failed to listen on any local network address. The server socket has fai | Started the smoke run again after the timing test had exited. |
| E13 | #18 | tpu | ssh exited with status 255 without output | The script now stores the process id in a file and kills only that process. |
| E14 | #19 | tpu | torch.OutOfMemoryError: the TPU ran out of memory while allocating tensor float32[4, 256, 151936] | Reduced the debugging micro-batch from 4 to 2. |
| E15 | #22 | local | json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0) | Downloaded the needed source files from the GitHub tags instead. |
| E16 | #25 | local | GraphQL: Base branch was modified. Review and try the merge again. (mergePullRequest) | succeeded on retry. From now on the script stops if a merge fails, and it checks that the fix is in the commit before a launch. |
| E17 | #28 | local | (eval):2: no matches found: /tmp/gl-*-tpu | Harmless: there was no socket to delete and the ssh connection worked. No change needed. |
| E18 | #29 | local | (eval):2: permission denied: bin/collect.py | Ran it as python3 bin/collect.py; all results were copied. |
| E19 | #30 | tpu | FutureWarning: evaluation_strategy is deprecated and will be removed in version 4.46 of Transformers. Use eval_strategy instea | Ignored: the argument works in the pinned transformers 4.43.3, so the original line stays unchanged. |
| E20 | #31 | gpu | FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead | Ignored: no effect on the run. |
| E21 | #32 | gpu | [WARNING] DeepSpeed Op Builder: Installed CUDA version 12.9 does not match the version torch was compiled with 12.1. Detected DS_ | Ignored: expected after the fix of E9; the operator compiled and the runs work. |
| E22 | #33 | gpu | UserWarning: TORCH_CUDA_ARCH_LIST is not set, all archs for visible cards are included for compilation | Ignored: no effect on the run. |
| E23 | #34 | gpu | UserWarning: do_sample is set to False. However, temperature/top_p/top_k is set -- this flag is only used in sample-base | Ignored: original behaviour on both hosts; the options have no effect with beam search. |
| E24 | #35 | gpu | UserWarning: Positional args are being deprecated, use kwargs instead (torch.nn.Module.state_dict) | Ignored: no effect on the saved model. |
| E25 | #36 | tpu | UserWarning: //TorchTpu/ApiStage/ExperimentalApi// the TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT environment variable is an experimen | Ignored: the cache works in 0.3.0 and does not change results. |
| E26 | #37 | tpu | UserWarning: //TorchTpu/Performance// TPU is using HIGHEST precision as requested, but performance may be significantly lower | Ignored: intended setting; it affects speed only. |
| E27 | #38 | local | There was a problem refreshing your current auth tokens: Reauthentication failed. cannot prompt during non-interactive execution. | open |
| E28 | #39 | local | ssh: connect to host port 22: Operation timed out | Computed the comparison with the same function from the local copies of both runs. The TPU metrics were checked to be identical to those saved earlier. |
| E29 | #40 | local | ModuleNotFoundError: No module named 'matplotlib' | Installed matplotlib in a temporary virtual environment. |

- **Ignored on purpose:** E19 to E26, all warnings without an effect on the results. They were recorded after attempt 6 and not when they were printed.
- **Still open:** E27.
- **Only outside any attempt:** E1, E2, E3, E4, E7, E9, E10, E11, E12, E13, E14, E15, E20, E21, E22, E24, E29.

## Agent effort and cost

| Phase | API calls | Input | Cache write | Cache read | Output | Estimated cost | Operation time |
|---|---|---|---|---|---|---|---|
| Selection and setup | 28 | 58 | 277,597 | 2,561,493 | 65,022 | $4.03 | 13.9 min |
| Migration | 93 | 2,902 | 356,598 | 23,581,985 | 127,367 | $10.13 | 23.7 min |
| Reporting | 10 | 22 | 48,660 | 1,250,398 | 20,525 | $1.05 | 4.2 min |
| **Total** | 131 | 2,982 | 682,855 | 27,393,876 | 212,914 | $15.21 | 41.8 min |

- Costs use the Claude Opus 5.5 list prices set for this study. The main session ran on Claude Opus 5.6, although the commit trailers name Opus 5.5 as the task prescribes. Two web lookups ran on Claude Haiku 5.5.
- Operation time excludes training runs and waits for replies. Work done while a run was in progress is therefore not counted, so the real working time is longer.
- Phase 1 ends at the first launch on the TPU (attempt 1). Usage is counted until this report was written.

| Machine | Hours on | Cost |
|---|---|---|
| TPU v5e ($1.20/h) | 4.64 h | $5.57 |
| GPU g2-standard-8 ($0.8536/h) | 11.94 h | $10.20 |
| Total | | $15.76 |

These are machine hours over the whole project, including setup, failed attempts and idle time. They are not the run time of the experiment.

## Records

[MIGRATION_LOG.md](MIGRATION_LOG.md) has the log and the final state, [attempts.jsonl](attempts.jsonl) one line per attempt, and [trace/](trace/) the logs, results and errors of every run.
