from pathlib import Path
from typing import List, Optional, Union, Iterator, Any, Tuple

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch

from omnichannel_model.base_classes.base_dataset import BaseIterableDataset
"""
Датасет и вспомогательные функции для формирования батчей.

     Пояснение к токенам:
 - 0...99  ->  **channel_id_cat**
 - 100...199  ->  **product_group_name_cat**
 - 200...231  ->  **comm_time_dom**
 - 250...262  ->  **comm_time_month**
 - 280...287  ->  **comm_time_dow**
 - 300...350  ->  **time_delta**
 - 400...401  ->  **channel_type**
 - 500...503  ->  **comm_type**

Количество коммуникаций с клиентом за два рассматриваемых года:
median =~ 396
mean =~ 345
"""


class TransformerIterableDataset(BaseIterableDataset):
    def __init__(
        self,
        data_path: Union[str, Path],
        window_stride: int = 128,
        train_enc_len: int = 256,
        train_dec_len: int = 64,
        inference: bool = False,
        oot_mode: bool = False,
        pad_idx: int = 599,
        **kwargs
    ):
        
        super().__init__(data_path=data_path, file_pattern="*.parquet", **kwargs)
        
        self.window_stride = window_stride
        self.train_enc_len = train_enc_len
        self.train_dec_len = train_dec_len
        self.inference = inference
        self.oot_mode = oot_mode
        self.full_window_size = self.train_enc_len + self.train_dec_len
        self.pad_idx = pad_idx
        
        self._base_positions = torch.arange(self.train_enc_len, dtype=torch.long)
        self._remainder_samples = []
        self._diag_file_count = 0
        self._diag_batch_count = 0
        
        self.total_rows = 0
        self.total_samples = 0
        self._estimate_size()
    
    def _estimate_expansion_factor(self, sample_file: Path) -> float:
        """
        Быстро считает среднее число окон на 1 клиента по срезу первого файла через PyArrow.
        """
        if self.inference:
            return 1.0
        col_name = "oot" if self.oot_mode else "value"
        try:
            pf = pq.ParquetFile(str(sample_file))
            if pf.metadata.num_rows == 0:
                return 1.0

            table = pf.read_row_group(0, columns=[col_name]).slice(0, 10_000)
            list_lens = pc.list_value_length(table[col_name]).fill_null(0).to_numpy()
            seq_lens = list_lens // 8
            n_rows = len(seq_lens)
            if n_rows == 0:
                return 1.0
            
            if self.oot_mode:
                step = self.window_stride
                valid_lens = seq_lens[seq_lens >= 2]
                if len(valid_lens) == 0:
                    return 0.0
                n_windows = np.sum(np.floor((valid_lens - 2) / step) + 1)
                return float(n_windows) / n_rows
            else:
                n_short = np.sum((seq_lens > 0) & (seq_lens < self.full_window_size))
                long_lens = seq_lens[seq_lens >= self.full_window_size]
                n_long = (
                    np.sum(np.floor((long_lens - self.full_window_size) / self.window_stride) + 1)
                    if len(long_lens) > 0 else 0
                )
                return float(n_short + n_long) / n_rows
        except Exception as e:
            self._get_logger().warning(f"Не удалось оценить expansion_factor: {e}")
            return 1.35
            
    def _estimate_size(self) -> None:
        """
        Аналог _estimate_size из OmniDataset: оценивает общее число сэмплов
        во всем датасете по метаданным Parquet-файлов (детерминированно на всех рангах).
        """
        self.total_rows = 0
        self.total_samples = 0
        if not self.files:
            return
        try:
            n_files = len(self.files)
            sample_size = min(n_files, 20)
            indices = np.linspace(0, n_files - 1, sample_size, dtype = int)
            sampled_files = [self.files[i] for i in indices]
            
            total_rows_sampled = sum(pq.read_metadata(str(f)).num_rows for f in sampled_files)
            avg_rows_per_file = total_rows_sampled / sample_size
            self.total_rows =int(avg_rows_per_file * n_files)
            
            expansion_factor = self._estimate_expansion_factor(sampled_files[0])
            self.total_samples = int(self.total_rows * expansion_factor * self.file_fraction)
            
            if self.process_idx == 0:
                print(
                    f"[Dataset Size] files={n_files}, avg_rows/file={avg_rows_per_file:.0f}, "
                    f"total_rows={int(self.total_rows):,}, expansion={expansion_factor:.2f}, "
                    f"total_samples={self.total_samples:,}"
                )
        except Exception as e:
            self._get_logger().warning(f"Ошибка в _estimate_size: {e}")
            self.total_samples = len(self.files) * 100_000
            
            
    def __len__(self) -> int:
        return max(1, self.total_samples // self.batch_size)
        
    def _pack_batch(self, samples: list) -> dict:
        B = len(samples)
        
        enc_batch = np.full((B, self.train_enc_len, 8), fill_value = self.pad_idx, dtype=np.int64)
        enc_mask = np.zeros((B, self.train_enc_len), dtype=np.int64)

        epk_ids = np.empty(B, dtype=np.int64)

        if self.inference:
            report_dts = []
            for i, (enc_values, epk_id, report_dt) in enumerate(samples):
                enc_len = min(len(enc_values), self.train_enc_len)
                if enc_len > 0:
                    enc_batch[i, :enc_len] = enc_values[:enc_len]
                    enc_mask[i, :enc_len] = 1
                epk_ids[i] = epk_id
                report_dts.append(report_dt)
                
            return {
                "encoder_input": torch.from_numpy(enc_batch).long(),
                "positions": self._base_positions.unsqueeze(0).expand(B, -1),
                "encoder_attention_mask": torch.from_numpy(enc_mask).long(),
                "epk_id": torch.from_numpy(epk_ids).long(),
                "report_dt": report_dts,
            }

        dec_batch = np.full((B, self.train_dec_len, 8), fill_value = self.pad_idx, dtype=np.int64)
        dec_mask = np.zeros((B, self.train_dec_len), dtype=np.int64)
        
        for i, (enc_values, dec_values, epk_id) in enumerate(samples):
            enc_len = min(len(enc_values), self.train_enc_len)
            dec_len = min(len(dec_values), self.train_dec_len)
            
            if enc_len > 0:
                enc_batch[i, :enc_len] = enc_values[:enc_len]
                enc_mask[i, :enc_len] = 1
            
            if dec_len > 0:
                dec_batch[i, :dec_len] = dec_values[:dec_len]
                dec_mask[i, :dec_len] = 1
            
            epk_ids[i] = epk_id
        
        dec_tensor = torch.from_numpy(dec_batch).long()
        dec_mask_tensor = torch.from_numpy(dec_mask).long()
        
        result = {
            "encoder_input": torch.from_numpy(enc_batch).long(),
            "decoder_input": dec_tensor[:, :-1, :],
            "positions": self._base_positions.unsqueeze(0).expand(B, -1),
            "encoder_attention_mask": torch.from_numpy(enc_mask).long(),
            "targets": dec_tensor[:, 1:, :],
            "target_mask": dec_mask_tensor[:, 1:],
            "epk_id": torch.from_numpy(epk_ids).long(),
        }
        
        return result
    
    
    def _extract_flat_seq(self, arrow_col) -> Tuple[np.ndarray, np.ndarray]:
        array = arrow_col.combine_chunks() if hasattr(arrow_col, 'combine_chunks') else arrow_col
        flat_values = array.values.to_numpy(zero_copy_only=False)
        offsets = array.offsets.to_numpy(zero_copy_only=False) // 8
        flat_events = np.asarray(flat_values, dtype = np.int64).reshape(-1, 8)
        return flat_events, offsets
   

    def _process_file(self, file_path: Path, remainder_df=None) -> Iterator[Any]:
            file_path_str = str(file_path)
            logger = self._get_logger()
            
            try:
                dataset = ds.dataset(file_path_str, format="parquet", partitioning="hive")
            except Exception as e:
                self._get_logger().error(f"Не удалось открыть {file_path_str}: {e}")
                return
            
            if self.inference:
                columns = ['epk_id', 'report_dt', 'value']
            elif self.oot_mode:
                columns = ['epk_id', 'history', 'oot']
            else:
                columns = ['epk_id', 'value']
            
            chunk_size = 4096
            
            try:  
                for batch_arrow in dataset.to_batches(columns=columns, batch_size=chunk_size):
                    if batch_arrow.num_rows == 0:
                        continue
                    
                    epk_ids = batch_arrow['epk_id'].to_numpy(zero_copy_only=False)
                    chunk_samples = []

                    if self.inference:
                        events, offsets = self._extract_flat_seq(batch_arrow['value'])
                        report_dts = batch_arrow['report_dt'].to_pylist()
                        
                        for i in range(len(epk_ids)):
                            values = events[offsets[i] : offsets[i + 1]]
                            if len(values) == 0:
                                continue
                            
                            enc_values = (
                                values[-self.train_enc_len:]
                                if len(values) > self.train_enc_len
                                else values
                            )
                            chunk_samples.append((enc_values, int(epk_ids[i]), str(report_dts[i])))
                    
                    elif self.oot_mode:
                        hist_events, hist_offsets = self._extract_flat_seq(batch_arrow['history'])
                        oot_events, oot_offsets = self._extract_flat_seq(batch_arrow['oot'])
                        step = max(1, self.window_stride)

                        for i in range(len(epk_ids)):
                            oot = oot_events[oot_offsets[i] : oot_offsets[i + 1]]
                            oot_len = len(oot)
                            if oot_len < 2:
                                continue
                            
                            epk_id = int(epk_ids[i])
                            history = hist_events[hist_offsets[i] : hist_offsets[i + 1]]
                            
                            for t in range(0, oot_len - 1, step):
                                context = np.concatenate([history, oot[:t]]) if t > 0 else history
                                
                                enc_values = context[-self.train_enc_len:] if len(context) > self.train_enc_len else context
                                dec_values = oot[t : t + self.train_dec_len]
                                
                                if len(dec_values) < 2:
                                    break
                                    
                                chunk_samples.append((enc_values, dec_values, epk_id))
                    else:
                        events, offsets = self._extract_flat_seq(batch_arrow['value'])
                        
                        for i in range(len(epk_ids)):
                            values =  events[offsets[i] : offsets[i+1]]
                            n_events = len(values)
                            if n_events == 0:
                                continue

                            epk_id = int(epk_ids[i])
                            
                            if n_events >= self.full_window_size:
                                for start_i in range(0, n_events - self.full_window_size + 1, self.window_stride):
                                    split_i = start_i + self.train_enc_len
                                    end_i = start_i + self.full_window_size
                                    
                                    chunk_samples.append((
                                        values[start_i:split_i],
                                        values[split_i:end_i],
                                        epk_id))
                                    
                            elif n_events >= self.train_enc_len:
                                chunk_samples.append((
                                    values[:-self.train_dec_len], 
                                    values[-self.train_dec_len:], 
                                    epk_id))
                            else:
                                dec_len = max(1, int(n_events * 0.1))
                                chunk_samples.append((
                                    values[:-dec_len],
                                    values[-dec_len:],
                                    epk_id))
                    
                    if not chunk_samples:
                        continue
                        
                    
                    if self.shuffle and self._is_train:
                        perm = self._np_gen.permutation(len(chunk_samples))
                        chunk_samples = [chunk_samples[idx] for idx in perm]
                        
                    if self._remainder_samples:
                        all_samples = self._remainder_samples + chunk_samples
                        self._remainder_samples = []
                    else:
                        all_samples = chunk_samples
                    
                    
                    # нарезаем на равные батчи
                    
                    n_total = len(all_samples)
                    for start_b in range(0, n_total, self.batch_size):
                        batch_slice = all_samples[start_b : start_b + self.batch_size]
                        if len(batch_slice) < self.batch_size:
                            self._remainder_samples = batch_slice
                            break
                        self._diag_batch_count += 1
                        yield self._pack_batch(batch_slice)
                
                
                if self._remainder_samples and not self.drop_last:
                    self._diag_batch_count += 1
                    yield self._pack_batch(self._remainder_samples)
                    self._remainder_samples = []
            
            
                self._diag_file_count += 1
                if self._diag_file_count % 5 == 0:
                    logger.info(
                        f'[DIAG] Прочитано файлов {self._diag_file_count}, '
                        f'отдано батчей: {self._diag_batch_count}'
                    )
                

            except Exception as e:
                logger.error(f'Ошибка при обработке файла {file_path_str}: {e}')
                    
                                
                                    
                                    
                                
                        
                        
                        
                                

           


    

    