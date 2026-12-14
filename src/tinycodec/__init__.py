"""TamilTTS-TinyCodec: 12 Hz Transformer + ConvNeXt + Residual VQ neural audio codec."""

from .components import (
    ChannelRMSNorm,
    CodecConv1d,
    CodecConvTranspose1d,
    ConvNeXtBlock,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
    TransformerStack,
)
from .config import (
    AudioConfig,
    CodecConfig,
    Config,
    DataConfig,
    TinyCodecConfig,
    TrainConfig,
)
from .decoder import AudioDecoder, DecoderStage, TinyCodecDecoder
from .discriminator import (
    CombinedDiscriminator,
    ComplexSTFTDiscriminator,
    MultiPeriodDiscriminator,
    MultiResolutionDiscriminator,
    PeriodDiscriminator,
)
from .encoder import AudioEncoder, EncoderStage, TinyCodecEncoder
from .losses import (
    DiscriminatorAdversarialLoss,
    FeatureMatchingLoss,
    GeneratorAdversarialLoss,
    MultiResolutionSTFTLoss,
    ReconstructionLoss,
)
from .model import AudioCodec, CodecOutput, TinyCodec, build_model
from .quantizer import (
    QuantizerOutput,
    ResidualVectorQuantizer,
    VectorQuantizer,
)

__all__ = [
    "Config",
    "CodecConfig",
    "TinyCodecConfig",
    "AudioConfig",
    "DataConfig",
    "TrainConfig",
    "AudioCodec",
    "CodecOutput",
    "TinyCodec",
    "build_model",
    "AudioEncoder",
    "EncoderStage",
    "TinyCodecEncoder",
    "AudioDecoder",
    "DecoderStage",
    "TinyCodecDecoder",
    "ChannelRMSNorm",
    "CodecConv1d",
    "CodecConvTranspose1d",
    "ConvNeXtBlock",
    "RMSNorm",
    "RotaryEmbedding",
    "TransformerBlock",
    "TransformerStack",
    "VectorQuantizer",
    "ResidualVectorQuantizer",
    "QuantizerOutput",
    "MultiResolutionSTFTLoss",
    "ReconstructionLoss",
    "FeatureMatchingLoss",
    "GeneratorAdversarialLoss",
    "DiscriminatorAdversarialLoss",
    "PeriodDiscriminator",
    "MultiPeriodDiscriminator",
    "ComplexSTFTDiscriminator",
    "MultiResolutionDiscriminator",
    "CombinedDiscriminator",
]
