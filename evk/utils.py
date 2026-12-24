from typing import Optional
import torch
import torch.nn as nn
from transformers import get_cosine_schedule_with_warmup


def build_optimizer(
    model: nn.Module,
    lr: float = 3e-4
) -> torch.optim.Optimizer:
    
    return torch.optim.AdamW(model.parameters(), lr=lr)

def build_scheduler(
    optimizer: torch.optim.Optimizer,
    steps_per_epoch: int,
    num_epochs: int,
    warmup_steps: Optional[int] = None,
    num_cycles: float = 0.5
):
    
    if warmup_steps is None:
        warmup_steps = max(1, steps_per_epoch // 10)
    
    total_training_steps = num_epochs * steps_per_epoch
    
    return get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps, 
        num_cycles=num_cycles,
    )

