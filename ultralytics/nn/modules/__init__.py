# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Ultralytics neural network modules.

This module provides access to various neural network components used in Ultralytics models, including convolution
blocks, attention mechanisms, transformer components, and detection/segmentation heads.

Examples:
    Visualize a module with Netron
    >>> from ultralytics.nn.modules import *
    >>> import torch
    >>> import os
    >>> x = torch.ones(1, 128, 40, 40)
    >>> m = Conv(128, 128)
    >>> f = f"{m._get_name()}.onnx"
    >>> torch.onnx.export(m, x, f)
    >>> os.system(f"onnxslim {f} {f} && open {f}")  # pip install onnxslim
"""

from .block import (
    C1,
    C2,
    C2PSA,
    C3,
    C3TR,
    CIB,
    DFL,
    ELAN1,
    PSA,
    SPP,
    SPPELAN,
    SPPF,
    A2C2f,
    AConv,
    ADown,
    Attention,
    BNContrastiveHead,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    C2fCIB,
    C2fPSA,
    C3Ghost,
    C3k2,
    C3x,
    CBFuse,
    CBLinear,
    ContrastiveHead,
    GhostBottleneck,
    HGBlock,
    HGStem,
    ImagePoolingAttn,
    MaxSigmoidAttnBlock,
    Proto,
    RepC3,
    RepNCSPELAN4,
    RepVGGDW,
    ResNetLayer,
    SCDown,
    TorchVision,

)
from .conv import (
    CBAM,
    ChannelAttention,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostConv,
    Index,
    LightConv,
    RepConv,
    SOADown,#改进
    SOADownLite,
    WASDownLite,# 改进
    SpatialAttention,
)
from .head import (
    OBB,
    Classify,
    Detect,
    LRPCHead,
    Pose,
    RTDETRDecoder,
    Segment,
    WorldDetect,
    YOLOEDetect,
    YOLOESegment,
    v10Detect,
)
from .transformer import (
    AIFI,
    MLP,
    DeformableTransformerDecoder,
    DeformableTransformerDecoderLayer,
    LayerNorm2d,
    MLPBlock,
    MSDeformAttn,
    TransformerBlock,
    TransformerEncoderLayer,
    TransformerLayer,
)

from .dpddown import DPDDown # 改进
from .spdconv import SPDConv # 改进
from .agsd import AGSD # 改进
from .espdconv import ESPDConv # 
from .spdlightdown import SPDLightDown # 改进
from .p2tinyrefine import P2TinyRefine # 改进
from .p2dualtinyrefine import P2DualTinyRefine # 改进
from .p2wavelettinyrefine import P2WaveletTinyRefine # 改进
from .p2dynamictinyhead import P2DynamicTinyHead # 改进
from .p2hfp_tinyrefine import P2HFPTinyRefine #改进
from .p2backbone_wtconv_hfe import P2BackboneWTConvHFE #
from .p2_tiny_refine_plus import P2TinyRefinePlus #
from .p2_msf_gate import P2MSFGatedFusion #
from .p2tinyrefine_v2 import P2TinyRefineV2 #
from .p2_rep_adapter import P2RepAdapter #
from .p2tinyrefine_cs import P2TinyRefineCS #
from .dysample import DySample #
from .p2_tfe import P2TileFeatureEnhance #
from .p2_gdua import P2GuidedDySample #
from .p2_gated_dysample import P2GatedDySample #
from .freq_dysample import FreqDySampleLite #
from .p2_ced_down import P2CEDDownLite #
from .scoped_dysample import ScopedDySample #
from .p2_sfrm import P2SFRM #
from .p2_sfrm_v2 import P2SFRMv2 #
from .p2_sfrm_v3 import P2SFRMv3 #
from .p2_sfrm_v11 import P2SFRMv11 #
from .p2_sfrm_v12 import P2SFRMv12 #
from .p2_sfrm_plus import P2SFRMPlus #
from .hr_detail_stem import HRDetailStem #
from .learnable_hr_detail_stem import SDES, LearnableHRDetailStem

from .context_blocks import (
    CEDLite,
    P2P3ContextGate,
    P2P34ContextGate,
    P2P3DualRangeContextGate,
    P2P3BiAlignDualContext,
    P2P3PKICandidateContextGate,
    P2P3SparseOTContextGate,
    P2P3SOAwareContextGate,
    P2P3ResidualContextGate,
    P2P3DySampleContextGate,
    CoordAttLite,
    BACA_Sparse_P2P3ContextGate,
    BACA_BoundaryFusion_P2P3ContextGate,
    LPMSLite,
    BACA_LPMS_P2P3ContextGate,
    P2P34ResidualCandidateContextGate,
    P2P34PKILSKContextGate,
    P2P34P3PKIContextGate,
    P2P34DGCFContextGate,
    P2P34CFPTLiteContextGate,
    P2P34CFPTLiteAlphaContextGate,
    P2P34OverLoCKLiteContextGate,
    P2P34OverLoCKLiteV2ContextGate,
    HSDCF,
    P2P34AdaptiveOverLoCKContextGate,
    P2P34OverLoCKContMixContextGate,
    P2P34InstanceGuidedOverLoCKContextGate,
) # 改进

__all__ = (
    "SDES",
    "HSDCF",
    "Conv",
    "Conv2",
    "LightConv",
    "SOADown",# 改进
    "SOADownLite",
    "WASDownLite",# 改进
    "RepConv",
    "DWConv",
    "DWConvTranspose2d",
    "ConvTranspose",
    "Focus",
    "GhostConv",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "Concat",
    "TransformerLayer",
    "TransformerBlock",
    "MLPBlock",
    "LayerNorm2d",
    "DFL",
    "HGBlock",
    "HGStem",
    "SPP",
    "SPPF",
    "C1",
    "C2",
    "C3",
    "C2f",
    "C3k2",
    "SCDown",
    "C2fPSA",
    "C2PSA",
    "C2fAttn",
    "C3x",
    "C3TR",
    "C3Ghost",
    "GhostBottleneck",
    "Bottleneck",
    "BottleneckCSP",
    "Proto",
    "Detect",
    "Segment",
    "Pose",
    "Classify",
    "TransformerEncoderLayer",
    "RepC3",
    "RTDETRDecoder",
    "AIFI",
    "DeformableTransformerDecoder",
    "DeformableTransformerDecoderLayer",
    "MSDeformAttn",
    "MLP",
    "ResNetLayer",
    "OBB",
    "WorldDetect",
    "YOLOEDetect",
    "YOLOESegment",
    "v10Detect",
    "LRPCHead",
    "ImagePoolingAttn",
    "MaxSigmoidAttnBlock",
    "ContrastiveHead",
    "BNContrastiveHead",
    "RepNCSPELAN4",
    "ADown",
    "SPPELAN",
    "CBFuse",
    "CBLinear",
    "AConv",
    "ELAN1",
    "RepVGGDW",
    "CIB",
    "C2fCIB",
    "Attention",
    "PSA",
    "TorchVision",
    "Index",
    "A2C2f",
    "CEDLite",# 改进
    "P2P3ContextGate",
    "P2P34ContextGate",
    "P2P3DualRangeContextGate",
    "P2P3BiAlignDualContext",
    "P2P3PKICandidateContextGate",
    "P2P3SparseOTContextGate",
    "P2P3SOAwareContextGate",
    "P2P3ResidualContextGate",
    "P2P3DySampleContextGate",
    "CoordAttLite",
    "BACA_Sparse_P2P3ContextGate",
    "BACA_BoundaryFusion_P2P3ContextGate",
    "LPMSLite",
    "BACA_LPMS_P2P3ContextGate",
    "P2P34ResidualCandidateContextGate",
    "P2WaveletTinyRefine",
)
