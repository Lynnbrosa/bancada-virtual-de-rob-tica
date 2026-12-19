"""Analise estrutural: malha de tetraedros, elementos finitos e veredito de
tensao (Fase 8)."""

from bancada.structure.fem import ElasticMaterial, FemResult, solve, von_mises
from bancada.structure.loads import (
    FaceForce,
    FaceTraction,
    FaceWrench,
    LoadCase,
    PointForce,
    Support,
    box_region,
    motor_flange_reaction,
    plane,
    resultant,
    simple_case,
    wrench_on_face,
)
from bancada.structure.mesh import (
    TetMesh,
    box_mesh,
    is_watertight,
    refine,
    tetrahedralize_surface,
)
from bancada.structure.printed import (
    PrintData,
    PrintedVerdict,
    apply_infill,
    printed_verdict,
    tension_across_layers,
)
from bancada.structure.verdict import (
    ReinforceRegion,
    StressVerdict,
    reinforce_region,
    stress_verdict,
)

__all__ = [
    "ElasticMaterial",
    "FaceForce",
    "FaceTraction",
    "FaceWrench",
    "FemResult",
    "LoadCase",
    "PointForce",
    "PrintData",
    "PrintedVerdict",
    "ReinforceRegion",
    "StressVerdict",
    "Support",
    "TetMesh",
    "apply_infill",
    "box_mesh",
    "box_region",
    "is_watertight",
    "motor_flange_reaction",
    "plane",
    "printed_verdict",
    "refine",
    "reinforce_region",
    "resultant",
    "simple_case",
    "solve",
    "stress_verdict",
    "tension_across_layers",
    "tetrahedralize_surface",
    "von_mises",
    "wrench_on_face",
]
