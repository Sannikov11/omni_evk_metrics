import logging
import math
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
from torchmetrics.functional.classification import binary_calibration_error

logger = logging.getLogger(__name__)


class SliceContext:
    """
    Контекст одного среза данных
    Делает хранит одну сортировку и один подсчёт суммы таргетов на всю группу,
    переиспользуя результат для gini, pr_auc, lift@k, cgain@k, oe, sales, avg_cr.
    """

    def __init__(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        self.preds_raw = preds.view(-1)
        self.targets_raw = targets.view(-1)
        self.n_samples: int = self.targets_raw.shape[0]

        self._preds: Optional[torch.Tensor] = None
        self._targets: Optional[torch.Tensor] = None
        self._total_pos: Optional[float] = None
        self._hist_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._top_k_cache: Dict[float, Tuple[float, int]] = {}

    @property
    def preds(self) -> torch.Tensor:
        if self._preds is None:
            self._preds = self.preds_raw.float()
        return self._preds

    @property
    def targets(self) -> torch.Tensor:
        if self._targets is None:
            self._targets = self.targets_raw.float()
        return self._targets

    @property
    def total_positives(self) -> float:
        if self._total_pos is None:
            self._total_pos = float(self.targets_raw.sum().item())
        return self._total_pos

    @property
    def hist_desc(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Одна сортировка на срез -> (counts_desc, pos_desc, neg_desc)
        по уникальным скорам в порядке убывания.
        """
        if self._hist_cache is None:
            sorted_preds, idx = torch.sort(self.preds, descending=True)
            sorted_targets = self.targets[idx]

            _, counts = torch.unique_consecutive(sorted_preds, return_counts=True)
            cum_counts = torch.cumsum(counts, dim=0)

            cum_pos = torch.cumsum(sorted_targets, dim=0, dtype=torch.float64)[cum_counts - 1]
            pos_desc = torch.diff(
                cum_pos,
                prepend=torch.zeros(1, dtype=torch.float64, device=cum_pos.device),
            )
            c_desc = counts.to(torch.float64)
            n_desc = c_desc - pos_desc
            self._hist_cache = (c_desc, pos_desc, n_desc)
        return self._hist_cache


def context_metric(func: Callable[..., float], **kwargs: Any) -> Callable[[SliceContext], float]:
    wrapped = partial(func, **kwargs) if kwargs else func
    setattr(wrapped, "needs_context", True)
    return wrapped


def gini(ctx: SliceContext) -> float:
    total_pos = ctx.total_positives
    total_neg = ctx.n_samples - total_pos
    if total_pos == 0.0 or total_neg == 0.0:
        raise ValueError("В срезе присутствует менее двух классов, расчёт Gini невозможен")

    _, pos_desc, neg_desc = ctx.hist_desc
    tp = torch.cumsum(pos_desc, dim=0)
    tp_prev = torch.cat([torch.zeros(1, dtype=torch.float64, device=tp.device), tp[:-1]])
    auc = torch.sum(neg_desc * (tp + tp_prev) * 0.5).item() / (total_pos * total_neg)
    return 200.0 * auc - 100.0


def pr_auc(ctx: SliceContext) -> float:
    total_pos = ctx.total_positives
    if total_pos == 0.0:
        return 0.0

    counts_desc, pos_desc, _ = ctx.hist_desc
    tp = torch.cumsum(pos_desc, dim=0)
    cum_counts = torch.cumsum(counts_desc, dim=0)

    precision = tp / cum_counts
    recall = tp / total_pos
    recall_prev = torch.cat([torch.zeros(1, dtype=torch.float64, device=recall.device), recall[:-1]])
    return torch.sum((recall - recall_prev) * precision).item()


def _captured_positives_top_k(ctx: SliceContext, k: float) -> Tuple[float, int]:
    if k in ctx._top_k_cache:
        return ctx._top_k_cache[k]

    n_top_k = int(ctx.n_samples * k)
    if n_top_k == 0:
        return 0.0, 0

    counts_desc, pos_desc, _ = ctx.hist_desc
    cum_counts = torch.cumsum(counts_desc, dim=0)

    idx = int(torch.searchsorted(cum_counts, n_top_k, right=False).item())
    if idx == 0:
        n_above, pos_above = 0.0, 0.0
    else:
        n_above = cum_counts[idx - 1].item()
        pos_above = pos_desc[:idx].sum().item()

    remaining = n_top_k - n_above
    cutoff_rate = (pos_desc[idx] / counts_desc[idx]).item()
    res = (pos_above + remaining * cutoff_rate, n_top_k)
    ctx._top_k_cache[k] = res
    return res


def lift_at_k(ctx: SliceContext, k: float = 0.1) -> float:
    if ctx.n_samples == 0 or ctx.total_positives == 0.0:
        return float("nan")
    global_rate = ctx.total_positives / ctx.n_samples

    captured_pos, n_top_k = _captured_positives_top_k(ctx, k)
    if n_top_k == 0:
        return float("nan")
    return (captured_pos / n_top_k) / global_rate


def cumulative_gain_at_k(ctx: SliceContext, k: float = 0.1) -> float:
    if ctx.total_positives == 0.0:
        return float("nan")

    captured_pos, n_top_k = _captured_positives_top_k(ctx, k)
    if n_top_k == 0:
        return float("nan")
    return captured_pos / ctx.total_positives


def oe_ratio(ctx: SliceContext) -> float:
    expected = ctx.preds.sum().item()
    if expected == 0.0:
        return float("nan")
    return ctx.total_positives / expected


calc_metrics_dict: Dict[str, Callable[..., float]] = {
    "gini": context_metric(gini),
    "pr_auc": context_metric(pr_auc),
    "avg_cr": context_metric(lambda ctx: ctx.total_positives / ctx.n_samples if ctx.n_samples > 0 else float("nan")),
    "sales": context_metric(lambda ctx: ctx.total_positives),
    "communications": context_metric(lambda ctx: float(ctx.n_samples)),
    "logloss": lambda p, t: nn.functional.binary_cross_entropy(p.clamp(1e-7, 1.0 - 1e-7), t).item(),
    "ece": lambda p, t: binary_calibration_error(p, t.int(), n_bins=20).item(),
    "oe": context_metric(oe_ratio),
    "lift@10%": context_metric(lift_at_k, k=0.1),
    "lift@30%": context_metric(lift_at_k, k=0.3),
    "lift@50%": context_metric(lift_at_k, k=0.5),
    "cgain@5%": context_metric(cumulative_gain_at_k, k=0.05),
    "cgain@10%": context_metric(cumulative_gain_at_k, k=0.1),
    "cgain@50%": context_metric(cumulative_gain_at_k, k=0.5),
}


def compute_channel_gini_aggregates(
    channel_metrics: Dict[Any, Dict[str, float]],
    gini_key: str = "gini",
    weight_key: str = "communications",
) -> Dict[str, float]:
    """
    рассчет: macro_gini, weighted_gini
    Каналы с NaN в gini исключаются
    """
    valid_ginis: List[float] = []
    valid_weights: List[float] = []

    for ch_name, m in channel_metrics.items():
        g = m.get(gini_key, float("nan"))
        w = m.get(weight_key, 0.0)
        if g is None or math.isnan(g):
            logger.warning(
                "Срез '%s' исключён из расчёта macro_gini/weighted_gini, т.к. %s=NaN",
                ch_name,
                gini_key,
            )
            continue
        valid_ginis.append(g)
        valid_weights.append(w)

    if not valid_ginis:
        return {"macro_gini": float("nan"), "weighted_gini": float("nan")}

    macro_gini = sum(valid_ginis) / len(valid_ginis)
    total_weight = sum(valid_weights)
    weighted_gini = (
        sum(g * w for g, w in zip(valid_ginis, valid_weights)) / total_weight
        if total_weight > 0
        else float("nan")
    )
    return {
        "macro_gini": macro_gini,
        "weighted_gini": weighted_gini,
    }


def flatten_metrics_dict(
    metrics_dict: Dict[str, Dict[str, Any]],
    slice_types: Optional[List[str]] = None,
    sep: str = "_",
) -> pd.DataFrame:
    """
    Превращает вложенный словарь метрик в плоский DataFrame.
    Кортежные ключи (например, (канал, продукт)) форматируются в строку
    """
    rows: List[Dict[str, Any]] = []
    for model_name, model_data in metrics_dict.items():
        for slice_type, slice_data in model_data.items():
            if slice_types is not None and slice_type not in slice_types:
                continue

            # уровень General
            if slice_data and all(isinstance(v, (int, float)) for v in slice_data.values()):
                row: Dict[str, Any] = {
                    "model": model_name,
                    "slice_type": slice_type,
                    "slice_name": "All",
                }
                row.update(slice_data)
                rows.append(row)
                continue

            # уровень конкретных срезов (ключ может быть строкой, числом или кортежем)
            for slice_entity, metrics in slice_data.items():
                if isinstance(slice_entity, tuple):
                    display_name = sep.join(str(part) for part in slice_entity)
                else:
                    display_name = str(slice_entity)

                if isinstance(metrics, dict):
                    row = {
                        "model": model_name,
                        "slice_type": slice_type,
                        "slice_name": display_name,
                    }
                    row.update(metrics)
                    rows.append(row)
                else:
                    logger.warning(
                        "Неожиданная структура метрик: %s -> %s -> %s",
                        model_name,
                        slice_type,
                        slice_entity,
                    )
    return pd.DataFrame(rows)
