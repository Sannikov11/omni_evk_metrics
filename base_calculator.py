import logging
from abc import ABC
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple, Union
import torch
from metrics import SliceContext, calc_metrics_dict, compute_channel_gini_aggregates
import re

_INT_RE = re.compile(r"^-?\d+$")
logger = logging.getLogger(__name__)
MetricFunc = Callable[..., float]

PROFILE_MODES_METRICS: Dict[str, Dict[str, List[str]]] = {
    "main": {
        "general":         ["gini", "pr_auc"] + ["lift@10%", "cgain@10%"] + ["logloss", "oe"] + ["avg_cr", "communications", "sales"],
        "channel":         ["gini", "pr_auc"] + ["lift@10%", "cgain@10%"] + ["logloss", "oe"] + ["avg_cr", "communications", "sales"],
        "channel_product": ["gini"] +           ["lift@10%", "cgain@10%"] +                     ["avg_cr", "communications", "sales"],
        "cold_start":      ["gini", "pr_auc"] + ["lift@10%", "cgain@10%"] +                     ["avg_cr", "communications", "sales"],
        "month":           ["gini", "pr_auc"] +                                                 ["avg_cr", "communications", "sales"],
        ###"segment": [],
    },
    "extended": {
        "general":         ["gini", "pr_auc", "lift@10%", "cgain@10%", "logloss", "oe", "avg_cr", "communications", "sales"],
        "channel":         ["gini", "pr_auc", "lift@10%", "cgain@10%", "logloss", "oe", "avg_cr", "communications", "sales"],
        "product":         ["gini", "pr_auc",                          "logloss", "oe", "avg_cr", "communications", "sales"],
        "channel_product": ["gini", "pr_auc",                          "logloss", "oe", "avg_cr", "communications", "sales"],
        "month":           ["gini", "pr_auc",                          "logloss", "oe", "avg_cr", "communications", "sales"],
        "channel_month":   ["gini", "pr_auc",                          "logloss", "oe", "avg_cr", "communications", "sales"],
        "cold_start":      ["gini", "pr_auc", "lift@10%", "cgain@10%", "logloss", "oe", "avg_cr", "communications", "sales"],
    },
}


# список режимов: имя_режима -> кортеж полей
# порядок полей определяет порядок элементов в ключе-кортеже результата.
MODE_REQUIRED_FIELDS: Dict[str, Tuple[str, ...]] = {
    "general": (),
    "product": ("product",),
    "channel": ("channel",),
    "month": ("month",),
   # "segment":("segment",),
    "channel_product": ("channel", "product"),
    "channel_month": ("channel", "month"),
    "channel_month_product": ("channel", "month", "product"),
    "cold_start": ("cold_start",),
}


# коды статусов для отдельного среза cold_start
COLD_START_LABELS: Dict[int, str] = {
    0: "unknown",
    1: "seen_pair",
    2: "new_channel",
    3: "unseen_product",
}
COLD_START_TO_CODE: Dict[str, int] = {v: k for k, v in COLD_START_LABELS.items()}


def _normalize_pair_elem(val: Any, f_map: Dict[int, str]) -> Any:
    """Если val — число (int или строка с числом) и есть словарь f_map, декодирует его"""
    if f_map and (
        isinstance(val, int)
        or (isinstance(val, str) and _INT_RE.fullmatch(val.strip()) is not None)
    ):
        return f_map.get(int(val), val)
    return val


class BaseCalculatorClass(ABC):
    """
    калькулятор метрик с поддержкой произвольных срезов.
    Новые срезы добавляются через MODE_REQUIRED_FIELDS или параметр custom_modes.
    cold_start можно не добавлять
    """

    def __init__(
        self,
        profile: str = "main",                                      # "main" или "extended"
        metrics: Optional[Dict[str, MetricFunc]] = None,            # дефолт: calc_metrics_dict
        modes: Optional[Union[str, List[str]]] = None,              # дефолт: срезы из выбранного profile
        mode_metrics: Optional[Dict[str, List[str]]] = None,        # дефолт: PROFILE_MODES_METRICS[profile]
        device: torch.device = torch.device("cpu"),
        decode_maps: Optional[Dict[str, Dict[int, str]]] = None,
        seen_pairs: Optional[Union[Set[Tuple[str, str]], FrozenSet[Tuple[str, str]]]] = None,
        custom_modes: Optional[Dict[str, Tuple[str, ...]]] = None,
    ) -> None:
        self.metrics_funcs = metrics if metrics is not None else calc_metrics_dict
        self.device = device
        self.decode_maps = dict(decode_maps) if decode_maps else {}

        # объединяем базовый MODE_REQUIRED_FIELDS режимов с custom_modes если переданы
        self.mode_registry: Dict[str, Tuple[str, ...]] = dict(MODE_REQUIRED_FIELDS)
        if custom_modes:
            self.mode_registry.update(custom_modes)

        # выбираем профиль метрик по срезам
        if mode_metrics is not None:
            self.mode_metrics = mode_metrics
        else:
            if profile not in PROFILE_MODES_METRICS:
                raise ValueError(
                    f"Неизвестный профиль: '{profile}'. "
                    f"Доступные: {list(PROFILE_MODES_METRICS.keys())}"
                )
            self.mode_metrics = PROFILE_MODES_METRICS[profile]

        # если modes не передан — берём все срезы из выбранного профиля
        if modes is None:
            self.modes = list(self.mode_metrics.keys())
        elif isinstance(modes, str):
            self.modes = [modes]
        else:
            self.modes = list(dict.fromkeys(modes))

        unknown_modes = [m for m in self.modes if m not in self.mode_registry]
        if unknown_modes:
            raise ValueError(
                f"Неизвестные режимы: {unknown_modes}. "
                f"Доступные: {list(self.mode_registry.keys())}"
            )

        # валидация имён метрик из mode_metrics против реестра self.metrics_funcs
        for mode in self.modes:
            m_list = self.mode_metrics.get(mode, [])
            unknown_m = [k for k in m_list if k not in self.metrics_funcs]
            if unknown_m:
                raise ValueError(
                    f"В режиме '{mode}' указаны неизвестные метрики: {unknown_m}. "
                    f"Доступные: {list(self.metrics_funcs.keys())}"
                )

        # cold_start - храним пары (product, channel), множество продуктов и каналов
        if seen_pairs is not None:
            p_map = self.decode_maps.get("product", {})
            c_map = self.decode_maps.get("channel", {})
            self.seen_pairs = frozenset(
                (_normalize_pair_elem(p, p_map), _normalize_pair_elem(c, c_map))
                for p, c in seen_pairs
            )
        else:
            self.seen_pairs = None

        self.seen_products = frozenset(p for p, _ in self.seen_pairs) if self.seen_pairs else frozenset()
        self.seen_channels = frozenset(c for _, c in self.seen_pairs) if self.seen_pairs else frozenset()

        # собираем все обязательные поля для выбранных режимов
        self.required_fields: Set[str] = set()
        for mode in self.modes:
            self.required_fields.update(self.mode_registry[mode])

        # если используется отдельный срез cold_start — в update() требуем product и channel
        if "cold_start" in self.required_fields:
            if self.seen_pairs is None:
                raise ValueError("Для среза 'cold_start' необходимо передать параметр seen_pairs.")
            self.required_fields.remove("cold_start")
            self.required_fields.update({"product", "channel"})

        self.reset()

    def reset(self) -> None:
        self._preds_buf: List[torch.Tensor] = []
        self._targets_buf: List[torch.Tensor] = []
        self._slices_buf: Dict[str, List[torch.Tensor]] = {
            field: [] for field in self.required_fields
        }

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        product_ids: Optional[torch.Tensor] = None,
        channel_ids: Optional[torch.Tensor] = None,
        month_ids: Optional[torch.Tensor] = None,
        **extra_slices: torch.Tensor,
    ) -> None:
        """
        сохраняет батч на CPU и валидирует наличие всех обязательных полей.

        для дополнительных полей группировки (если появилось какое-то новое)
        calculator.update(
            preds=preds,
            targets=targets,
            product_ids=pids,
            channel_ids=cids,
            new_field=torch.tensor(x), <-- имя аргумента совпадает с именем в MODE_REQUIRED_FIELDS
            new_field2=torch.tensor(x2), <-- имя аргумента совпадает с именем в MODE_REQUIRED_FIELDS
        )
        !!! "new_field": {1: "value1", ...},
            "new_field2": {1: "value1", ...} нужно добавить decode_maps
            (если не добавить закодируется исходным значением)
        """
        incoming: Dict[str, torch.Tensor] = dict(extra_slices)
        if product_ids is not None:
            incoming["product"] = product_ids
        if channel_ids is not None:
            incoming["channel"] = channel_ids
        if month_ids is not None:
            incoming["month"] = month_ids

        missing = self.required_fields - set(incoming.keys())
        if missing:
            raise ValueError(
                f"В update() не переданы обязательные поля для режимов {self.modes}: {sorted(missing)}"
            )

        p_cpu = preds.detach().cpu().view(-1)
        t_cpu = targets.detach().cpu().view(-1)
        batch_size = p_cpu.shape[0]

        if t_cpu.shape[0] != batch_size:
            raise ValueError(f"Несовпадение длин preds ({batch_size}) и targets ({t_cpu.shape[0]})")

        for field in self.required_fields:
            s_tensor = incoming[field].detach().cpu().view(-1)
            if s_tensor.shape[0] != batch_size:
                raise ValueError(
                    f"Несовпадение длины поля '{field}' ({s_tensor.shape[0]}) "
                    f"с размером батча ({batch_size})"
                )
            self._slices_buf[field].append(s_tensor)

        self._preds_buf.append(p_cpu)
        self._targets_buf.append(t_cpu)

    def compute(self, cpu_threads: int=2) -> Dict[str, Any]:
        """цикл по всем режимам"""
        if not self._preds_buf:
            logger.warning("Вызван compute() на пустом буфере калькулятора.")
            return {}

        results = {}
        n_threads = torch.get_num_threads()
        torch.set_num_threads(cpu_threads)

        all_preds = torch.cat(self._preds_buf)
        all_targets = torch.cat(self._targets_buf)
        all_slices: Dict[str, torch.Tensor] = {
            field: torch.cat(tensors) for field, tensors in self._slices_buf.items()
        }

        if any("cold_start" in self.mode_registry[m] for m in self.modes):
            all_slices["cold_start"] = self._build_cold_start_groups(
                all_slices["product"], all_slices["channel"]
            )
            self.decode_maps.setdefault("cold_start", COLD_START_LABELS)


        for mode in self.modes:
            fields = self.mode_registry[mode]
            metric_names = self.mode_metrics.get(mode)

            if len(fields) == 0:
                results[mode] = self._calc_metrics_on_slice(
                    all_preds, all_targets, slice_label=mode, metric_names=metric_names
                )
            else:
                results[mode] = self._calc_n_grouped_metrics(
                    all_preds,
                    all_targets,
                    all_slices,
                    fields,
                    mode_name=mode,
                    metric_names=metric_names,
                )

        # агрегаты поверх канального среза
        if "general" in results and "channel" in results:
            results["general"].update(compute_channel_gini_aggregates(results["channel"]))

        # агрегаты поверх продуктового среза втнутри канала
        if "channel" in results and "channel_product" in results:
            for ch_name, ch_metrics in results["channel"].items():
                # Собираем все пары (channel, product) для данного канала
                ch_products = {
                    key: m for key, m in results["channel_product"].items() if key[0] == ch_name
                }
                ch_metrics["weighted_gini"] = compute_channel_gini_aggregates(ch_products)["weighted_gini"]
        torch.set_num_threads(n_threads)
        return results


    def _decode_or_raw(self, field: str, raw_id: int) -> Any:
        """декодирует ID через decode_maps, если словарь для поля задан - иначе возвращает int"""
        f_map = self.decode_maps.get(field)
        return f_map.get(int(raw_id)) if f_map else int(raw_id)


    def _get_cold_start_status(self, id_by_field: Dict[str, int]) -> Optional[str]:
        if self.seen_pairs is None:
            return None

        has_p = "product" in id_by_field
        has_c = "channel" in id_by_field

        if has_p and has_c:
            p_val = self._decode_or_raw("product", id_by_field["product"])
            c_val = self._decode_or_raw("channel", id_by_field["channel"])
            if p_val is None or c_val is None:
                return "unknown"
            if (p_val, c_val) in self.seen_pairs:
                return "seen_pair"
            return "new_channel" if p_val in self.seen_products else "unseen_product"

        if has_p:
            p_val = self._decode_or_raw("product", id_by_field["product"])
            if p_val is None:
                return "unknown"
            return "seen_product" if p_val in self.seen_products else "unseen_product"

        if has_c:
            c_val = self._decode_or_raw("channel", id_by_field["channel"])
            if c_val is None:
                return "unknown"
            return "seen_channel" if c_val in self.seen_channels else "unseen_channel"

        return None


    def _build_cold_start_groups(
        self, product_ids: torch.Tensor, channel_ids: torch.Tensor
    ) -> torch.Tensor:
        stacked = torch.stack([product_ids, channel_ids], dim=1)
        unique_pairs, inverse = torch.unique(stacked, dim=0, return_inverse=True)

        codes = [
            COLD_START_TO_CODE[self._get_cold_start_status({"product": pid, "channel": cid})]
            for pid, cid in unique_pairs.tolist()
        ]
        return torch.tensor(codes, dtype=torch.long)[inverse]


    def _calc_n_grouped_metrics(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        all_slices: Dict[str, torch.Tensor],
        fields: Tuple[str, ...],
        mode_name: str,
        metric_names: Optional[List[str]] = None,
    ) -> Dict[Any, Dict[str, Any]]:
        """
        группировка по N полям.
        Порядок полей в `fields` задаёт порядок элементов в ключе-кортеже.
        Если передан `seen_pairs` и среди полей есть 'product' или 'channel',
        в каждую строку результата добавляется колонка 'cold_start'.
        """
        if len(fields) == 1:
            unique_raw, inverse = torch.unique(all_slices[fields[0]], return_inverse=True)
            unique_rows = [[v] for v in unique_raw.tolist()]
        else:
            stacked = torch.stack([all_slices[f] for f in fields], dim=1)
            unique_raw, inverse = torch.unique(stacked, dim=0, return_inverse=True)
            unique_rows = unique_raw.tolist()

        order = torch.argsort(inverse)
        counts = torch.bincount(inverse).tolist()
        preds_chunks = torch.split(preds[order], counts)
        targets_chunks = torch.split(targets[order], counts)

        has_cold_start = (
            self.seen_pairs is not None
            and ("product" in fields or "channel" in fields)
        )

        res = {}
        for raw_ids, p_chunk, t_chunk in zip(unique_rows, preds_chunks, targets_chunks):
            decoded = [
                self.decode_maps.get(f, {}).get(int(val), int(val))
                for f, val in zip(fields, raw_ids)
            ]
            # для одиночного среза ключ — скаляр, для составного — кортеж в порядке fields
            key = decoded[0] if len(fields) == 1 else tuple(decoded)

            slice_metrics = self._calc_metrics_on_slice(
                p_chunk,
                t_chunk,
                slice_label=f"{mode_name}:{key}",
                metric_names=metric_names,
            )

            if has_cold_start:
                id_by_field = dict(zip(fields, raw_ids))
                slice_metrics["cold_start"] = self._get_cold_start_status(id_by_field)

            res[key] = slice_metrics

        return res

    def _calc_metrics_on_slice(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        slice_label: str = "",
        metric_names: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Расчёт всех метрик на одном срезе"""
        if self.device.type != "cpu":
            preds = preds.to(self.device)
            targets = targets.to(self.device)

        ctx = SliceContext(preds, targets)
        res = {}

        names_to_calc = metric_names if metric_names is not None else list(self.metrics_funcs.keys())

        for name in names_to_calc:
            func = self.metrics_funcs[name]
            try:
                if getattr(func, "needs_context", False):
                    val = func(ctx)
                else:
                    val = func(ctx.preds, ctx.targets)
                res[name] = val.item() if isinstance(val, torch.Tensor) else float(val)
            except Exception as e:
                logger.warning(
                    "[METRICS] Ошибка расчёта метрики '%s' на срезе '%s': %s. Записан NaN.",
                    name,
                    slice_label,
                    e,
                )
                res[name] = float("nan")
        return res

