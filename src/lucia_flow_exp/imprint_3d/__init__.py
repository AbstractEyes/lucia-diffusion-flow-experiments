"""Runtime Procedural 3D Scene, Deterministic Blob-Cluster Undertone & Hip-Attached 3D Imprint Pretraining."""

from .blob_undertone import (
    UNDERTONE_CHANNELS,
    BlobUndertoneBundle,
    ClusterSummary,
    build_deterministic_3d_undertone,
    extract_undertone_from_real_image,
    make_blob_correlated_noise,
    undertone_from_scene_snap,
)
from .hip_adapter import (
    Hip3DImprintAdapter,
    Hip3DWrappedUnifiedFlowDiT,
    SubPredictor3DHead,
    compute_subpredictor_3d_loss,
)
from .scene3d import (
    BACKGROUND_ARCHETYPES,
    BLOB_ASSEMBLIES,
    ID_FIRST_BLOB,
    ID_FLOOR,
    ID_SKY,
    ID_SURFACE,
    ID_WALL,
    Primitive3D,
    Scene3DSnap,
    Scene3DSpec,
    build_random_scene_spec,
    render_scene_3d,
)

__all__ = [
    "BACKGROUND_ARCHETYPES",
    "BLOB_ASSEMBLIES",
    "ID_SKY",
    "ID_FLOOR",
    "ID_WALL",
    "ID_SURFACE",
    "ID_FIRST_BLOB",
    "Primitive3D",
    "Scene3DSpec",
    "Scene3DSnap",
    "build_random_scene_spec",
    "render_scene_3d",
    "UNDERTONE_CHANNELS",
    "ClusterSummary",
    "BlobUndertoneBundle",
    "build_deterministic_3d_undertone",
    "undertone_from_scene_snap",
    "extract_undertone_from_real_image",
    "make_blob_correlated_noise",
    "Hip3DImprintAdapter",
    "SubPredictor3DHead",
    "Hip3DWrappedUnifiedFlowDiT",
    "compute_subpredictor_3d_loss",
]
