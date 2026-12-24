import os
import gc
import polars as pl
import numpy as np
import torch
import torch.distributed as dist
from tqdm.auto import tqdm
import subprocess

from omnichannel_model.evk.metrics import EVKCalculator

def to_device(batch: dict, device: torch.device):
    return {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v 
            for k, v in batch.items()
        }

def train_cycle(
    model,
    accelerator,
    loader,
    optimizer,
    scheduler,
    epoch=0,
    writer = None,
):
    model.train()
    unwrapped_model = accelerator.unwrap_model(model)
    device = accelerator.device
    epoch_losses = []
   
    try:
        steps_per_epoch  = len(loader) // accelerator.num_processes
        total_len = int(len(loader) // accelerator.num_processes * 1.1)
    except Exception:
        steps_per_epoch = 0
        total_len = None
       
    pbar = tqdm(
        loader,
        total=total_len,
        desc=f"Epoch {epoch}",
        disable=not accelerator.is_local_main_process,
    )
   
    data_iter = iter(pbar)
    idx = 0
    
    while True:
        has_data = torch.ones(1, device=device)
        try:
            batch = next(data_iter)
        except StopIteration:
            has_data.zero_()

        if dist.is_initialized():
            dist.all_reduce(has_data, op=dist.ReduceOp.MIN)
        if has_data.item() < 0.5:
            break

        batch = to_device(batch, device)
       
        optimizer.zero_grad()
        outputs = model(batch)
        
        losses_dict = model.module.calculate_loss(
            outputs=outputs,
            targets=batch['targets'],
            target_mask=batch['target_mask']
        )
        
        total_loss = losses_dict['total'] if isinstance(losses_dict, dict) else losses_dict
           
        accelerator.backward(total_loss)
        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
       
        if scheduler:
            scheduler.step()

        loss_val = total_loss.item()
        epoch_losses.append(loss_val)
        
        if accelerator.is_local_main_process:
            if idx % 100 == 0:
                avg_loss = float(np.mean(epoch_losses[-100:]))
                current_lr = optimizer.param_groups[0]["lr"]
                desc = f"Epoch: {epoch} | Batch: {idx + 1} | Loss: {loss_val:.4f} (avg: {avg_loss:.4f})"
                pbar.set_description(desc)
                
                if writer is not None:
                    global_step = epoch * steps_per_epoch + idx + 1
                    writer.add_scalar('Train/Loss_step', loss_val, global_step)
                    writer.add_scalar('Train/Loss_ma100', avg_loss, global_step)
                    
                    writer.add_scalar('Train/LR', current_lr, global_step)
                    
                    if isinstance(losses_dict, dict):
                        for head_name in ('channel', 'product', 'bin', 'stage'):
                            if head_name in losses_dict:
                                writer.add_scalar(
                                    f'Train_Heads/loss_{head_name}',
                                    losses_dict[head_name].item(),
                                    global_step,
                                )
        idx+=1
    
    pbar.close()
    gc.collect()
                    
    return epoch_losses


@torch.no_grad()
def eval_cycle(model, loader, accelerator, calculator: EVKCalculator = None):

    model.eval()
    unwrapped_model = accelerator.unwrap_model(model)
    device = accelerator.device
    
    if calculator is None:
        calculator = EVKCalculator(device = device)
    else:
        calculator.reset()
    
    try:
        total_len = int(len(loader) // accelerator.num_processes * 1.1)
    except Exception:
        total_len = None
    
    pbar = tqdm(
        loader,
        total=total_len,
        desc="Validation",
        disable=not accelerator.is_local_main_process,
    )

    data_iter = iter(pbar)
    
    while True:
        has_data = torch.ones(1, device=device)
        try:
            batch = next(data_iter)
        except StopIteration:
            has_data.zero_()

        if dist.is_initialized():
            dist.all_reduce(has_data, op=dist.ReduceOp.MIN)
        if has_data.item() < 0.5:
            break

        batch = to_device(batch, device)
        
        outputs = model(batch)
        
        losses_dict = model.module.calculate_loss(
            outputs, batch['targets'], target_mask=batch['target_mask']
        )
        
        calculator.update(
            outputs=outputs,
            targets=batch['targets'],
            target_mask=batch['target_mask'],
            losses_dict=losses_dict
        )

    pbar.close()
    accelerator.wait_for_everyone()
    
    results = calculator.compute(accelerator)
    
    return results

def _flush_to_parquet(buf_epk, buf_dt, buf_emb, out_path: str, hdfs_target_dir: str = None):
    if not buf_epk:
        return

    df = pl.DataFrame(
        {
            "epk_id": np.concatenate(buf_epk),
            "report_dt": buf_dt,
            "embedding": np.concatenate(buf_emb),
        },
        schema={
            "epk_id": pl.Int64,
            "report_dt": pl.String,
            "embedding": pl.List(pl.Float32),
        },
    )
    df.write_parquet(out_path)

    if hdfs_target_dir:
        subprocess.run(
            f"hdfs dfs -put -f {out_path} {hdfs_target_dir}/",
            shell=True,
        )

    buf_epk.clear()
    buf_dt.clear()
    buf_emb.clear()


@torch.no_grad()
def score_cycle(
    model,
    loader,
    accelerator,
    output_dir: str,
    hdfs_target_dir: str = None,
    save_every_n_batches: int = 500,
):
    model.eval()
    device = accelerator.device
    rank = accelerator.process_index

    os.makedirs(output_dir, exist_ok=True)
    
    try:
        total_len = int(len(loader) // accelerator.num_processes * 1.1)
    except Exception:
        total_len = None
        
    pbar = tqdm(
        loader,
        total=total_len,
        desc="Scoring",
        disable=not accelerator.is_local_main_process,
    )

    buf_epk, buf_dt, buf_emb = [], [], []
    part_idx = 0

    for step, batch in enumerate(pbar, start=1):
        batch = to_device(batch, device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            embeddings = model.forward(encoder_input = batch['encoder_input'],
                                   positions = batch['positions'],
                                   encoder_attention_mask = batch['encoder_attention_mask'])

        buf_epk.append(batch["epk_id"].cpu().numpy())
        buf_dt.extend(batch["report_dt"])
        buf_emb.append(embeddings.float().cpu().numpy())

        if step % save_every_n_batches == 0:
            out_path = os.path.join(output_dir, f"evk_embeddings_rank_{rank}_part_{part_idx}.parquet")
            _flush_to_parquet(buf_epk, buf_dt, buf_emb, out_path, hdfs_target_dir)
            part_idx += 1

    if buf_epk:
        out_path = os.path.join(output_dir, f"evk_embeddings_rank_{rank}_part_{part_idx}.parquet")
        _flush_to_parquet(buf_epk, buf_dt, buf_emb, out_path, hdfs_target_dir)

    pbar.close()
    gc.collect()
    accelerator.wait_for_everyone()