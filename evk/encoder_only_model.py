import torch
import torch.nn as nn

try:
    from pydantic.dataclasses import dataclass
    from pydantic import ConfigDict
    config = ConfigDict(arbitrary_types_allowed=True)
    final_dataclass = dataclass(config=config)
except:
    from dataclasses import dataclass
    final_dataclass = dataclass
    
from omnichannel_model.base_classes.base_configs import (
    BaseModelConfigClass,
    BaseModelArtifactsClass
)

import omnichannel_model.base_classes.base_blocks as bb

@final_dataclass
class CommunicationModelConfig(BaseModelConfigClass):

    vocab_input_dim: int = 600       # Было vocab=600
    vocab_channel: int = 32          # Для выходной головы channel
    vocab_product: int = 44        # Для выходной головы product
    vocab_bin: int = 6             # Для выходной головы bin
    vocab_stage: int = 5            # Для выходной головы stage
    
    hid_dim: int = 256
    num_heads: int = 2
    max_positions: int = 512
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dropout: float = 0.1
    pad_idx: int = 599
    
class CommunicationEncoderOnly(nn.Module):
    """
    Изолированный энкодер, адаптированный только для возвращения эмбеддингов пользователей.
    """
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
        
    def forward(
        self,
        encoder_input: torch.Tensor,
        positions: torch.Tensor,
        encoder_attention_mask: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:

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
        
        return encoder_output[:, 0, :]
