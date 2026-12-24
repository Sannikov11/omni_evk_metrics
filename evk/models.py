from typing import Optional, Dict
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from omnichannel_model.base_classes.base_configs import (
    BaseModelConfigClass,
    BaseModelArtifactsClass
)
from omnichannel_model.base_classes.base_model import BaseModelClass
from  omnichannel_model.evk.configs import CommunicationModelConfig
import omnichannel_model.base_classes.base_blocks as bb

class CommunicationEncoder(nn.Module):
    def __init__(self, config: CommunicationModelConfig):
        super().__init__()
        
        
        self.hid_dim = config.hid_dim
        
        ### Единый слой эмбеддингов для всех признаков коммуникации
        self.input_embeddings = nn.Embedding(
            config.vocab_input_dim, 
            config.hid_dim, 
            padding_idx = config.pad_idx
        )
        
        ### Энкодер-блок для агрегации признаков внутри одного события
        self.input_proj_layer = bb.EncoderBlock(
            n_embed=config.hid_dim, 
            n_head=config.num_heads, 
            drop_rate=config.dropout
        )
        
        ### Обучаемый CLS токен одного события
        self.input_pad_vector = nn.Parameter(
            torch.randn(1, 1, 1, config.hid_dim) / 10
        )
        self.input_dropout = nn.Dropout(config.dropout)
        
        ### Позиционные эмбеддинги для токенов в последовательности
        self.position_embeddings = nn.Embedding(
            config.max_positions, config.hid_dim
        )

        ### Основной стек слоев энкодера
        self.Encoder = nn.ModuleList([
            bb.EncoderBlock(
                n_embed=config.hid_dim, 
                n_head=config.num_heads, 
                drop_rate=config.dropout
            ) for _ in range(config.num_encoder_layers)
        ])
            
        self.ln_enc = nn.LayerNorm(config.hid_dim)
        
    def forward(self, 
                encoder_input, 
                positions, 
                encoder_attention_mask=None, 
                **kwargs
               ):

        ### Переводим признаки в эмбеддинги: (B, T, 8) -> (B, T, 8, hid_dim)
        encoder_input = self.input_embeddings(encoder_input)
        
        ### Добавляем обучаемый CLS-вектор на 0-ю позицию каждого события:  (B, T, 8, hid_dim) -> (B, T, 9, hid_dim)
        encoder_input = torch.cat([
            self.input_pad_vector.repeat(encoder_input.shape[0], encoder_input.shape[1], 1, 1), 
            encoder_input
        ], dim=2)
        
        encoder_input = self.input_dropout(encoder_input)
        
        ### (B, T, 9, hid_dim) -> (B * T, 9, hid_dim)
        dim_0, dim_1, dim_2, dim_3 = encoder_input.shape
        encoder_input = encoder_input.view(-1, dim_2, dim_3)
        
        ### Self-Attention внутри каждого события (между его признаками)
        encoder_input = self.input_proj_layer(encoder_input) 

        if isinstance(encoder_input, tuple):
             encoder_input = encoder_input[0]
        
        ### (B * T, 9, hid_dim) -> (B, T, 9, hid_dim)
        encoder_input = encoder_input.view(dim_0, dim_1, dim_2, dim_3)
        
        ### Берем 0-й вектор для каждого события:
        ### (B, T, 9, hid_dim) -> (B, T, hid_dim)
        encoder_input = encoder_input[:, :, 0, :]
        
        ### Добавляем позиционные эмбеддинги
        positions_emb = self.position_embeddings(positions)
        encoder_input = encoder_input + positions_emb
        
        ### Готовим маску внимания
        if encoder_attention_mask is not None:
            encoder_attention_mask = (1 - encoder_attention_mask) * torch.finfo(encoder_input.dtype).min
            encoder_attention_mask = encoder_attention_mask.unsqueeze(1).unsqueeze(1)
            encoder_attention_mask = encoder_attention_mask.to(encoder_input.dtype)
        
        ### Прогоняем полученную последовательность через стек энкодер слоев
        encoder_output = encoder_input
        for layer in self.Encoder:
            out = layer(encoder_output, attn_mask=encoder_attention_mask)
            encoder_output = out[0] if isinstance(out, tuple) else out
        
        encoder_output = self.ln_enc(encoder_output)
        
        return encoder_output, encoder_attention_mask

class CommunicationDecoderHead(nn.Module):
    def __init__(
        self,
        config: CommunicationModelConfig,
        shared_embeddings=None,    
        shared_proj_layer=None,
        shared_pad_vector=None,
    ):
        super().__init__()
        
        # Логика связывания весов с энкодером
        # Позволяет кодировать события в декодере тем же слоем, что и в энкодере
        if shared_embeddings is not None:
            self.input_embeddings = shared_embeddings
        else:
            self.input_embeddings = nn.Embedding(
                config.vocab_input_dim,
                config.hid_dim,
                padding_idx = config.pad_idx
            )
            
        if shared_proj_layer is not None:
            self.input_proj_layer = shared_proj_layer
        else:
            self.input_proj_layer = bb.EncoderBlock(
                n_embed=config.hid_dim, n_head=config.num_heads, drop_rate=config.dropout
            )
            
        if shared_pad_vector is not None:
            self.input_pad_vector = shared_pad_vector
        else:
            self.input_pad_vector = nn.Parameter(torch.randn(1, 1, 1, config.hid_dim) / 10)
        
        self.input_dropout = nn.Dropout(config.dropout)
        
        # Позиционные эмбеддинги для шагов внури окна декодера
        self.position_embeddings = nn.Embedding(
            config.max_positions, config.hid_dim
        )
        
        # Стек блоков декодера
        self.Decoder = nn.ModuleList([
            bb.DecoderBlock(
                n_embed=config.hid_dim, n_head=config.num_heads, drop_rate=config.dropout
            ) for _ in range(config.num_decoder_layers)
        ])
            
        self.ln_dec = nn.LayerNorm(config.hid_dim)
        
        # Головы для предсказаний (4 линейных классификатора под задачу)
        self.head_channel = nn.Linear(config.hid_dim, config.vocab_channel)
        self.head_product = nn.Linear(config.hid_dim, config.vocab_product)
        self.head_bin = nn.Linear(config.hid_dim, config.vocab_bin)
        self.head_stage = nn.Linear(config.hid_dim, config.vocab_stage)
        
    def forward(
        self, 
        decoder_input, 
        encoder_output, 
        encoder_mask_prepared, 
        additional_embedding=None, 
        **kwargs
    ):
        # Аналогино энкодеру сворачиваем 8 признаков каждого события в единый CLS токен
        decoder_input = self.input_embeddings(decoder_input)
        
        decoder_input = torch.cat([
            self.input_pad_vector.repeat(decoder_input.shape[0], decoder_input.shape[1], 1, 1), 
            decoder_input
        ], dim=2)
        
        decoder_input = self.input_dropout(decoder_input)
        dim_0, dim_1, dim_2, dim_3 = decoder_input.shape
        decoder_input = decoder_input.view(-1, dim_2, dim_3)
        decoder_input = self.input_proj_layer(decoder_input)
        
        if isinstance(decoder_input, tuple):
            decoder_input = decoder_input[0]
            
        decoder_input = decoder_input.view(dim_0, dim_1, dim_2, dim_3)
        decoder_input = decoder_input[:, :, 0, :]
        
        # Добавляем позиционные эмбеддинги декодера
        dec_positions = torch.arange(dim_1, device = decoder_input.device).unsqueeze(0)
        decoder_input = decoder_input + self.position_embeddings(dec_positions)
        
        # При налаичии внешнего эмбеддинга доклеиваем его в конец послеовательности декодера
        if additional_embedding is not None:
            if len(additional_embedding.shape) == 2:
                additional_embedding = additional_embedding.unsqueeze(1)
            decoder_input = torch.cat([decoder_input, additional_embedding], dim=1)
        decoder_output = decoder_input
        
        # Прогоняем последовательность через стек слоев Декодера с cross-attention на контекст
        for layer in self.Decoder:
            out = layer(decoder_output, encoder_output, attn_mask=encoder_mask_prepared)
            decoder_output = out[0] if isinstance(out, tuple) else out
        
        decoder_output = self.ln_dec(decoder_output)
        
        # Возвращаем словарь логитов по 4 головам
        return {
           'channel': self.head_channel(decoder_output),
           'product': self.head_product(decoder_output),
           'bin': self.head_bin(decoder_output),
           'stage': self.head_stage(decoder_output)
        }

class CommunicationModelFull(BaseModelClass):
    
    ConfigClass = CommunicationModelConfig
    
    def __init__(
        self,
        config: CommunicationModelConfig,
        artifacts: Optional[BaseModelArtifactsClass] = None
    ):
        super().__init__(config, artifacts)
        
        # Инициализируем энкодер и декодер с общими весами входного кодирования событий
        self.encoder = CommunicationEncoder(config)
        self.decoder = CommunicationDecoderHead(
            config=config,
            shared_embeddings=self.encoder.input_embeddings,
            shared_proj_layer=self.encoder.input_proj_layer,
            shared_pad_vector=self.encoder.input_pad_vector,
        )
        
        self.apply(self._init_weights)
        
    def forward(self, input_batch: Dict[str, torch.Tensor], **kwargs) -> Dict[str, torch.Tensor]:
        
        # Кодируем историю в энкодере
        enc_output, enc_mask = self.encoder(
            encoder_input=input_batch['encoder_input'],
            positions=input_batch['positions'],
            encoder_attention_mask=input_batch.get('encoder_attention_mask')
        )
        
        # Предсказываем логиты следующих событий в декодере
        outputs = self.decoder(
            decoder_input=input_batch['decoder_input'],
            encoder_output=enc_output,
            encoder_mask_prepared=enc_mask,
            additional_embedding=input_batch.get('additional_embedding')
        )
        
        return outputs
    
    def calculate_loss(
        self, 
        outputs: Dict[str, torch.Tensor], 
        targets: torch.Tensor, 
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        target_mask = kwargs.get('target_mask')
        
        if target_mask is None:
            target_mask = torch.ones(targets.shape[:-1], device=targets.device)
            
        total_loss = 0.0
        task_losses = {}
        
        # Конфигурация задач (имя, индекс в targets, сдвиг, вес лосса)
        tasks_config = {
            'channel': {'col_idx': 0, 'offset': 0,   'weight': 0.75},
            'product': {'col_idx': 1, 'offset': 100, 'weight': 0.50},
            'bin':     {'col_idx': 5, 'offset': 300, 'weight': 0.25},
            'stage':   {'col_idx': 7, 'offset': 500, 'weight': 1.00}
        }
        
        for head_name, task in tasks_config.items():
            if head_name not in outputs:
                continue
                
            pred = outputs[head_name]   
            current_target = targets[:, :, task['col_idx']]
            
            # Сдвигаем глобальный ID токена в локальный индекс класса
            if task['offset'] > 0:
                current_target = current_target - task['offset']
            
            safe_target = current_target.clone()
            
            # Маскируем паддинги и невалидные значения индексов значения индексов значением -100
            num_classes = pred.size(-1)
            mask_condition = (target_mask == 0)
            if task['offset'] > 0:
                mask_condition = mask_condition | (current_target < 0) | (current_target >= num_classes)
            
            safe_target[mask_condition] = -100
            
            # Считаем лосс, игнорируя замаскированные позиции
            loss = F.cross_entropy(
                pred.reshape(-1, pred.size(-1)), 
                safe_target.reshape(-1).long(), 
                ignore_index=-100
            )
            
            task_losses[head_name] = loss
            total_loss += task['weight'] * loss
            
        task_losses['total'] = total_loss
        return task_losses
    
    def predict(self, 
                input_batch: Dict[str, torch.Tensor],
                last_token_only: bool = True,
                **kwargs) -> Dict[str, torch.Tensor]:
        
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_batch)
            predictions = {}
            
            # Смещения для обратного перевода локального индекса словаря в глобальный ID токена словаря
            OFFSETS = {
                'channel': 0,
                'product': 100,
                'bin': 300,
                'stage': 500
            }

            for key, logits in outputs.items():
                predictions_ids = torch.argmax(logits, dim=-1)
                real_ids = predictions_ids + OFFSETS[key]
                
                if last_token_only:
                    predictions[key] = real_ids[:, -1]
                else:
                    predictions[key] = real_ids
                    
            return predictions

 

