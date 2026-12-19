"""Oficina de CAD parametrico (Fase 6B): arvore de features, massa e inercia do
solido exato, exportacao e peca por script.

Importar este pacote nao importa o build123d: o kernel so e carregado quando uma
funcao que constroi ou exporta e chamada (bancada.cad.build.load_kernel).
"""

from bancada.cad.build import (
    BuildResult,
    CadError,
    FeatureError,
    FeatureReport,
    KernelUnavailableError,
    MassProperties,
    MaterialError,
    ResolvedParam,
    SolidResult,
    build,
    build_solid,
    find_material,
    kernel_version,
    load_kernel,
    mass_properties,
    result_from_solid,
)
from bancada.cad.cache import CachedBuild, cache_key, cached_build
from bancada.cad.export import (
    MeshCheck,
    PrintOrientation,
    StlExport,
    check_stl,
    export_3mf,
    export_glb,
    export_step,
    export_stl,
    orient_for_print,
    tessellate,
)
from bancada.cad.expr import ExprError, Value, evaluate, resolve_params
from bancada.cad.schema import PECA_SUFFIX, PecaDoc, load_peca
from bancada.cad.script import (
    DEFAULT_SCRIPT_TIMEOUT_S,
    ENV_TIMEOUT,
    ScriptError,
    build_script,
    resolve_script,
    run_script,
    script_timeout,
)

__all__ = [
    "DEFAULT_SCRIPT_TIMEOUT_S",
    "ENV_TIMEOUT",
    "PECA_SUFFIX",
    "BuildResult",
    "CachedBuild",
    "CadError",
    "ExprError",
    "FeatureError",
    "FeatureReport",
    "KernelUnavailableError",
    "MassProperties",
    "MaterialError",
    "MeshCheck",
    "PecaDoc",
    "PrintOrientation",
    "ResolvedParam",
    "ScriptError",
    "SolidResult",
    "StlExport",
    "Value",
    "build",
    "build_script",
    "build_solid",
    "cache_key",
    "cached_build",
    "check_stl",
    "evaluate",
    "export_3mf",
    "export_glb",
    "export_step",
    "export_stl",
    "find_material",
    "kernel_version",
    "load_kernel",
    "load_peca",
    "mass_properties",
    "orient_for_print",
    "resolve_params",
    "resolve_script",
    "result_from_solid",
    "run_script",
    "script_timeout",
    "tessellate",
]
