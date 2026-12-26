"""tt-1-Base (v0.5-Agent-Eco): Attention-Free, Key-Value-Free, Sparse Brain-Region,
Agent-Native, Surprise-Driven Self-Growing Neural Architecture.
"""

from .config import RoleID, TT1Config
from .model import TT1Model, chunked_linear_cross_entropy
from .growth import BrainGrowthController
from .sleep import SleepConsolidator
from .optim import MuonAdamW
from .archive import EpisodicArchive
from .compress import apply_weight_compression
from .triton_scan import fused_signed_scan
from .triton_gdn2 import inv_unit_lower_tri, triton_gdn2_intra_chunk_prep
from .delta3d import SparseDeltaRegions3D, chunkwise_delta_scan
from .stable_gdn2 import (
    SparseStableGDN2Regions3D,
    ZeroCenteredRMSNorm,
    chunkwise_stable_gdn2_scan,
    sequential_stable_gdn2_reference,
)
from .persistent import PersistentResult, PersistentRunner, PersistentTaskSpec

__all__ = [
    "RoleID",
    "TT1Config",
    "TT1Model",
    "chunked_linear_cross_entropy",
    "BrainGrowthController",
    "SleepConsolidator",
    "MuonAdamW",
    "EpisodicArchive",
    "apply_weight_compression",
    "fused_signed_scan",
    "inv_unit_lower_tri",
    "triton_gdn2_intra_chunk_prep",
    "SparseDeltaRegions3D",
    "chunkwise_delta_scan",
    "SparseStableGDN2Regions3D",
    "ZeroCenteredRMSNorm",
    "chunkwise_stable_gdn2_scan",
    "sequential_stable_gdn2_reference",
    "PersistentRunner",
    "PersistentTaskSpec",
    "PersistentResult",
]
