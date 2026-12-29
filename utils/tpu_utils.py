"""TorchTPU support for the training script."""
import math
import os

import torch
from torch.optim.optimizer import Optimizer
from utils.trainer_utils import LionTrainer


def tpu_available() -> bool:
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is None or not accelerator.is_available():
        return False
    return accelerator.current_accelerator().type == "tpu"


class MasterWeightAdamW(Optimizer):
    """The optimizer that the original command really uses, reproduced for one TPU.

    The script asks for Lion, but its DeepSpeed config offloads the optimizer to the CPU, and accelerate 0.33 then
    replaces the optimizer with `DeepSpeedCPUAdam(optimizer.param_groups)` (Accelerator._prepare_deepspeed). This is
    AdamW with the Lion parameter group's lr and betas (0.9, 0.95), eps 1e-8 and bias correction.

    The learning rate stays constant. In the original run, Trainer creates the scheduler for a first optimizer, and
    LionTrainer.create_optimizer then builds a second one, which trains without any scheduler. The schedule shows up
    in the logs only; here it changes `param_groups` for the same logs, and the update uses `effective_lr`.

    DeepSpeed ZeRO accumulates gradients in bf16, casts them to fp32, clips them by their global norm, updates fp32
    master weights and copies these back to the bf16 parameters. Weight decay is 0 in all scripts and not supported.
    """

    def __init__(self, params, lr, betas, eps=1e-8, weight_decay=0.0, max_grad_norm=1.0):
        if weight_decay != 0:
            raise NotImplementedError("MasterWeightAdamW supports only weight_decay=0")
        self.max_grad_norm = max_grad_norm
        self.last_grad_norm = None
        self.effective_lr = lr
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay, "step": 0})
        self._update = torch.compile(self._update_all, backend="tpu", dynamic=False)

    @staticmethod
    def _update_all(grads, masters, ms, vs, step_size, bias2, max_grad_norm: float, beta1: float, beta2: float, eps: float):
        grads = [g.float() for g in grads]
        norm = torch.stack([g.square().sum() for g in grads]).sum().sqrt()
        scale = 1.0 / torch.clamp((norm + 1e-6) / max_grad_norm, min=1.0)
        out = [], [], [], []
        for g, p, m, v in zip(grads, masters, ms, vs):
            g = g * scale
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g * g
            p = p - step_size * m / (v.sqrt() * bias2 + eps)
            for o, t in zip(out, (p, m, v, p.to(torch.bfloat16))):
                o.append(t)
        return *out, norm

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            for p in params:
                if not self.state[p]:
                    self.state[p]["master"] = p.detach().float().clone()
                    self.state[p]["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    self.state[p]["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            states = [self.state[p] for p in params]
            group["step"] += 1
            beta1, beta2 = group["betas"]
            # Tensors and not Python numbers, so that a new value does not recompile the update
            scalar = lambda x: torch.tensor(x, dtype=torch.float32, device=params[0].device)
            masters, ms, vs, new_params, self.last_grad_norm = self._update(
                [p.grad for p in params], *([s[k] for s in states] for k in ("master", "exp_avg", "exp_avg_sq")),
                scalar(self.effective_lr / (1 - beta1 ** group["step"])), scalar(1 / math.sqrt(1 - beta2 ** group["step"])),
                self.max_grad_norm, beta1, beta2, group["eps"],
            )
            for p, s, w, m, v, n in zip(params, states, masters, ms, vs, new_params):
                s["master"], s["exp_avg"], s["exp_avg_sq"] = w, m, v
                p.copy_(n)


class _LossOnly(torch.nn.Module):
    """Returns only the loss, so that the logits are not an output of the compiled graph."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, labels):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss


class TPULionTrainer(LionTrainer):
    """LionTrainer for one TPU without DeepSpeed: compiled loss, and the optimizer that DeepSpeed effectively runs."""

    def create_optimizer(self):
        self.optimizer = MasterWeightAdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.args.learning_rate,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            weight_decay=self.args.weight_decay,
            max_grad_norm=self.clip_norm,
        )
        return self.optimizer

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Clipping is part of the optimizer step, as in DeepSpeed. Trainer must not clip a second time.
        self.clip_norm, self.args.max_grad_norm = self.args.max_grad_norm, 0.0
        self._loss_fn = None

    def compute_loss(self, model, inputs, return_outputs=False):
        assert not return_outputs
        if self._loss_fn is None:
            self._loss_fn = torch.compile(_LossOnly(model), backend="tpu", dynamic=False)
        return self._loss_fn(inputs["input_ids"], inputs["attention_mask"], inputs["labels"])

    def log(self, logs, *args, **kwargs):
        if "loss" in logs and self.optimizer.optimizer.last_grad_norm is not None:
            logs = {"loss": logs.pop("loss"), "grad_norm": self.optimizer.optimizer.last_grad_norm.item(), **logs}
        super().log(logs, *args, **kwargs)

    def _save_optimizer_and_scheduler(self, output_dir):
        # torch.save cannot be relied on for "tpu" tensors, so the state goes to the CPU first
        state = torch.utils._pytree.tree_map_only(torch.Tensor, lambda t: t.cpu(), self.optimizer.state_dict())
        torch.save(state, os.path.join(output_dir, "optimizer.pt"))
        torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
