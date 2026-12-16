"""Neuromodulated Core-Periphery Network (NCPN v2) package."""

from ncpn.modules import (
    GHRRBinding,
    HRRBinding,
    NCPNv2,
    PeripheryEncoder,
    RecurrentDeepCortex,
    TopographicExpertCortex,
    TwoTierHopfieldMemory,
    compute_topoloss,
    compute_v1_topology_loss,
)

from ncpn.models_real import (
    DualNetModel,
    FSCNetModel,
    LeanNCPNConfig,
    LeanNCPNv21,
    MoDGateModel,
    MonolithicCoreClassifier,
    TitansMACModel,
)

__all__ = [
    "GHRRBinding",
    "HRRBinding",
    "NCPNv2",
    "PeripheryEncoder",
    "RecurrentDeepCortex",
    "TopographicExpertCortex",
    "TwoTierHopfieldMemory",
    "compute_topoloss",
    "compute_v1_topology_loss",
    "LeanNCPNConfig",
    "LeanNCPNv21",
    "MonolithicCoreClassifier",
    "MoDGateModel",
    "TitansMACModel",
    "DualNetModel",
    "FSCNetModel",
]
