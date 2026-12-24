import os
import pandas as pd
import torch
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassF1Score, MulticlassAccuracy, MulticlassAveragePrecision


def build_evk_metric_collection(device):
    
    metrics = MetricCollection({
        'f1_channel': MulticlassF1Score(num_classes=32, average='macro'),
        'f1_product': MulticlassF1Score(num_classes=44, average='macro'),
        'f1_bin': MulticlassF1Score(num_classes=6, average='macro'),
        'f1_stage': MulticlassF1Score(num_classes=5, average='macro'),
        
        'prec_at_1_channel': MulticlassAccuracy(num_classes=32, top_k=1, average='macro'),
        'prec_at_3_channel': MulticlassAccuracy(num_classes=32, top_k=3, average='macro'),
        
        'prec_at_1_product': MulticlassAccuracy(num_classes=44, top_k=1, average='macro'),
        'prec_at_3_product': MulticlassAccuracy(num_classes=44, top_k=3, average='macro'),
        
        'ap_bin': MulticlassAveragePrecision(num_classes=6, average='macro', thresholds=100),
        'ap_stage': MulticlassAveragePrecision(num_classes=5, average='macro', thresholds=100)
    }).to(device)
    
    for metric in metrics.values():
        metric.sync_on_compute = False
    
    return metrics


class EVKCalculator:
    
    def __init__(self, device: torch.device):
        self.device = device
        self.metrics = build_evk_metric_collection(device)
        self.reset()
    
    def reset(self):
        
        self.local_losses = []
        self.local_channel_losses = []
        self.local_product_losses = []
        self.local_bin_losses = []
        self.local_stage_losses = []

        self.local_samples_count = 0       # число окон (клиентов) в батчах
        self.local_valid_tokens_count = 0  # число валидных токенов (target_mask > 0)
        self.metrics.reset()
        
    
    @torch.no_grad()
    def update(
        self, 
        outputs: torch.Tensor,
        targets: torch.Tensor,
        target_mask: torch.Tensor,
        losses_dict: dict = None,
    ):
        if losses_dict is not None:
            if 'total' in losses_dict:
                self.local_losses.append(losses_dict['total'].detach().cpu())
            if 'channel' in losses_dict:
                self.local_channel_losses.append(losses_dict['channel'].detach().cpu())
            if 'product' in losses_dict:
                self.local_product_losses.append(losses_dict['product'].detach().cpu())
            if 'bin' in losses_dict:
                self.local_bin_losses.append(losses_dict['bin'].detach().cpu())
            if 'stage' in losses_dict:
                self.local_stage_losses.append(losses_dict['stage'].detach().cpu())
        
        mask = target_mask > 0

        self.local_samples_count += int(targets.size(0))
        self.local_valid_tokens_count += int(mask.sum().item())
        
        if 'channel' in outputs:
            logits = outputs['channel']
            head_targets = targets[:, :, 0]
            
            pred_labels = logits.argmax(dim=-1)
            valid_preds = pred_labels[mask]
            valid_targets = head_targets[mask]
            
            self.metrics['f1_channel'].update(valid_preds, valid_targets)
            self.metrics['prec_at_1_channel'].update(valid_preds, valid_targets)
            
            top3_indices = logits.topk(k=3, dim=-1).indices
            valid_top3 = top3_indices[mask]

            pseudo_probs = torch.zeros(valid_top3.size(0), 32, device=self.device)
            pseudo_probs.scatter_(1, valid_top3, 1.0)
            
            self.metrics['prec_at_3_channel'].update(pseudo_probs, valid_targets)
            
            del pred_labels, valid_preds, top3_indices, valid_top3, pseudo_probs
        
        if 'product' in outputs:
            logits = outputs['product']
            head_targets = targets[:, :, 1] - 100
            
            pred_labels = logits.argmax(dim=-1)
            valid_preds = pred_labels[mask]
            valid_targets = head_targets[mask]
            
            self.metrics['f1_product'].update(valid_preds, valid_targets)
            self.metrics['prec_at_1_product'].update(valid_preds, valid_targets)
            
            top3_indices = logits.topk(k=3, dim=-1).indices
            valid_top3 = top3_indices[mask]
            
            pseudo_probs = torch.zeros(valid_top3.size(0), 44, device=self.device)
            pseudo_probs.scatter_(1, valid_top3, 1.0)
            
            self.metrics['prec_at_3_product'].update(pseudo_probs, valid_targets)
            
            del pred_labels, valid_preds, top3_indices, valid_top3, pseudo_probs
        
        if 'bin' in outputs:
            logits = outputs['bin']
            head_targets = targets[:, :, 5] - 300
            
            pred_labels = logits.argmax(dim=-1)
            valid_preds = pred_labels[mask]
            valid_targets = head_targets[mask]
            self.metrics['f1_bin'].update(valid_preds, valid_targets)
            
            preds = torch.softmax(logits, dim=-1)
            valid_probs = preds[mask]
            self.metrics['ap_bin'].update(valid_probs, valid_targets)
            
            del pred_labels, valid_preds, preds, valid_probs
        
        if 'stage' in outputs:
            logits = outputs['stage']
            head_targets = targets[:, :, 7] - 500
            
            pred_labels = logits.argmax(dim=-1)
            valid_preds = pred_labels[mask]
            valid_targets = head_targets[mask]
            self.metrics['f1_stage'].update(valid_preds, valid_targets)
            
            preds = torch.softmax(logits, dim=-1)
            valid_probs = preds[mask]
            self.metrics['ap_stage'].update(valid_probs, valid_targets)
            
            del pred_labels, valid_preds, preds, valid_probs
            
    
    @torch.no_grad
    def compute(self, accelerator):
        final_metrics = {}

        counts_tensor = torch.tensor(
            [self.local_samples_count, self.local_valid_tokens_count, len(self.local_losses)],
            device=self.device,
            dtype=torch.long,
        )
        global_counts = accelerator.reduce(counts_tensor, reduction="sum")

        if accelerator.is_main_process:
            final_metrics['num_samples'] = int(global_counts[0].item())
            final_metrics['num_valid_tokens'] = int(global_counts[1].item())
            final_metrics['num_batches'] = int(global_counts[2].item())
            print(
                f"[VAL INFO] Наблюдений (окон): {final_metrics['num_samples']:,} | "
                f"Валидных событий (токенов): {final_metrics['num_valid_tokens']:,} | "
                f"Батчей: {final_metrics['num_batches']:,}"
            )
        
        if accelerator.is_main_process:
            print("Расчёт лоссов")
        
        for key, loss_list in [
            ('total', self.local_losses),
            ('channel', self.local_channel_losses),
            ('product', self.local_product_losses),
            ('bin', self.local_bin_losses),
            ('stage', self.local_stage_losses)
        ]:
            local_sum = sum(loss_list) if loss_list else 0.0
            local_count = len(loss_list) if loss_list else 0

            sum_tensor = torch.tensor([local_sum], device=accelerator.device)
            count_tensor = torch.tensor([local_count], device=accelerator.device, dtype=torch.float32)

            total_sum = accelerator.reduce(sum_tensor, reduction="sum")
            total_count = accelerator.reduce(count_tensor, reduction="sum")

            if accelerator.is_main_process and total_count.item() > 0:
                final_metrics[f'loss_{key}'] = (total_sum / total_count).item()
    
        if accelerator.is_main_process:
            print("Расчёт метрик")

        for name, metric in self.metrics.items():
            local_value = metric.compute()

            if local_value.numel() == 1:
                global_value = accelerator.reduce(local_value.unsqueeze(0), reduction="mean")
            else:
                global_value = accelerator.reduce(local_value, reduction="mean")

            if accelerator.is_main_process:
                final_metrics[name] = global_value.item() if global_value.numel() == 1 else global_value.mean().item()

            metric.reset()


        torch.cuda.empty_cache()
        return final_metrics if accelerator.is_main_process else {}
    

def save_metrics_to_excel(
    metrics_rows: list,
    excel_path: str,
) -> pd.DataFrame:
    if not metrics_rows:
        return pd.DataFrame()

    df = pd.DataFrame(metrics_rows)
    os.makedirs(os.path.dirname(os.path.abspath(excel_path)), exist_ok=True)
    df.to_excel(excel_path, index=False)
    print(f"[METRICS] Сохранено в Excel: {excel_path}")
    return df
