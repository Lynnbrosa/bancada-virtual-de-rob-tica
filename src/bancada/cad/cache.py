"""Cache em disco da geometria construida.

Chave: sha256 de (formato do cache, versao do build123d, schema_version, params
efetivos e features do documento). Material, nome e pontos de fixacao ficam FORA da
chave e do arquivo: o cache guarda so o solido (BREP) e o relato das features. Massa
e inercia sao recalculadas a cada leitura com a densidade atual da biblioteca, entao
trocar o material ou corrigir a densidade nunca devolve numero velho.

O solido relido do BREP e um Compound do build123d; o volume bate com o original
dentro do arredondamento de ponto flutuante (conferido em tests/test_cad_cache.py).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bancada.cad.build import (
    BuildResult,
    FeatureReport,
    _resolved,
    build_solid,
    find_material,
    kernel_version,
    load_kernel,
    result_from_solid,
)
from bancada.cad.expr import resolve_params
from bancada.cad.schema import PecaDoc

# Mude quando o significado de uma feature mudar em build.py: invalida tudo.
CACHE_FORMAT = 1


def _effective_params(doc: PecaDoc, params: Mapping[str, Any] | None) -> dict[str, str]:
    merged = {k: str(v) for k, v in doc.params.items()}
    for k, v in (params or {}).items():
        merged[k] = v if isinstance(v, str) else repr(v)
    return merged


def cache_key(doc: PecaDoc, params: Mapping[str, str | int | float] | None = None) -> str:
    payload = {
        "format": CACHE_FORMAT,
        "kernel": kernel_version(),
        "schema_version": doc.schema_version,
        "params": _effective_params(doc, params),
        "features": doc.model_dump(mode="json", include={"features"})["features"],
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedBuild:
    result: BuildResult
    key: str
    # True quando o solido veio do disco, sem executar a arvore.
    hit: bool


def cached_build(
    doc: PecaDoc,
    library: Any,
    cache_dir: Path | str,
    params: Mapping[str, str | int | float] | None = None,
) -> CachedBuild:
    """build() com cache. Falha de feature nao e guardada: levanta como em build()."""
    bd = load_kernel()
    find_material(library, doc.material)
    key = cache_key(doc, params)
    folder = Path(cache_dir)
    brep = folder / f"{key}.brep"
    meta = folder / f"{key}.json"

    if brep.is_file() and meta.is_file():
        try:
            info = json.loads(meta.read_text(encoding="utf-8"))
            solid = bd.import_brep(str(brep))
            features = tuple(FeatureReport(**f) for f in info["features"])
            warnings = tuple(str(w) for w in info["warnings"])
        except Exception:
            # Arquivo de cache estragado: reconstroi e regrava.
            solid = None
        if solid is not None:
            # Os parametros sao resolvidos de novo (barato, sem kernel) para o
            # resultado trazer a lista como em build().
            merged = _effective_params(doc, params)
            resolved = _resolved(merged, resolve_params(merged))
            result = result_from_solid(
                doc.name,
                solid,
                doc.material,
                library,
                params=resolved,
                features=features,
                mounts=tuple(doc.mounts),
                warnings=warnings,
            )
            return CachedBuild(result, key, True)

    geo = build_solid(doc, params)
    folder.mkdir(parents=True, exist_ok=True)
    tmp_brep = folder / f"{key}.brep.tmp{os.getpid()}"
    tmp_meta = folder / f"{key}.json.tmp{os.getpid()}"
    bd.export_brep(geo.solid, str(tmp_brep))
    tmp_meta.write_text(
        json.dumps(
            {
                "features": [{"id": f.id, "op": f.op, "volume": f.volume} for f in geo.features],
                "warnings": list(geo.warnings),
            }
        ),
        encoding="utf-8",
    )
    # O .json entra por ultimo: leitura so considera acerto com os dois arquivos.
    os.replace(tmp_brep, brep)
    os.replace(tmp_meta, meta)
    result = result_from_solid(
        doc.name,
        geo.solid,
        doc.material,
        library,
        params=geo.params,
        features=geo.features,
        mounts=tuple(doc.mounts),
        warnings=geo.warnings,
    )
    return CachedBuild(result, key, False)
