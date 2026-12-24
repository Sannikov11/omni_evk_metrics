from dataclasses import dataclass, asdict
from ..base_classes.base_configs import BaseModelArtifactsClass, BaseModelConfigClass
try:
    from pydantic.dataclasses import dataclass
    from pydantic import ConfigDict
    config = ConfigDict(arbitrary_types_allowed=True)
    final_dataclass = dataclass(config=config)
except:
    from dataclasses import dataclass
    final_dataclass = dataclass
    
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