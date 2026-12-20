"""Documento da peca (`*.peca.yaml`) e mensagens de kernel ausente. Nao depende do
extra `cad`: nada aqui chama o build123d."""

import builtins
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from bancada.cad.build import KernelUnavailableError, load_kernel
from bancada.cad.schema import PECA_SUFFIX, Furo, PecaDoc, load_peca

FIXTURES = Path(__file__).parent / "fixtures" / "cad"
EXAMPLE = FIXTURES / "suporte_ficticio.peca.yaml"

SKETCH = {"id": "base", "op": "esboco", "plane": "XY", "entities": [{"circulo": {"d": "10 mm"}}]}
BODY = {"id": "corpo", "op": "extrudar", "sketch": "base", "distance": "5 mm"}


def _doc(features, **extra):
    return {"name": "p", "material": "teste.material-ficticio", "features": features, **extra}


def test_architecture_example_validates():
    """O exemplo da secao 21 (item 5) do ARCHITECTURE.md, com material ficticio."""
    assert EXAMPLE.name.endswith(PECA_SUFFIX)
    doc = load_peca(EXAMPLE)
    assert [f.id for f in doc.features] == ["base", "corpo", "furos"]
    assert doc.final_feature == "furos"
    hole = doc.features[2]
    assert isinstance(hole, Furo)
    assert hole.on.direcao == "+Z"
    assert hole.pattern.circular.n == 6
    assert doc.mounts[0].name == "flange"


def test_bare_number_becomes_text_expression():
    doc = PecaDoc.model_validate(_doc([SKETCH, BODY], params={"n": 6, "folga": 0.5}))
    assert doc.params == {"n": "6", "folga": "0.5"}


def test_unknown_field_is_refused():
    with pytest.raises(ValidationError):
        PecaDoc.model_validate(_doc([SKETCH, {**BODY, "profundidade": "3 mm"}]))
    with pytest.raises(ValidationError):
        PecaDoc.model_validate(_doc([SKETCH, BODY], cor="azul"))


def test_duplicate_id_is_refused():
    with pytest.raises(ValidationError, match="id repetido: 'base'"):
        PecaDoc.model_validate(_doc([SKETCH, SKETCH, BODY]))


def test_reference_must_come_before():
    with pytest.raises(ValidationError, match="tem que ser um esboço declarado antes"):
        PecaDoc.model_validate(_doc([BODY, SKETCH]))
    fillet = {"id": "f", "op": "filete", "target": "nada", "edges": "todas", "r": "1 mm"}
    with pytest.raises(ValidationError, match="cita 'nada'"):
        PecaDoc.model_validate(_doc([SKETCH, BODY, fillet]))


def test_reference_kind_is_checked():
    fillet = {"id": "f", "op": "filete", "target": "base", "edges": "todas", "r": "1 mm"}
    with pytest.raises(ValidationError, match="'base' é um esboço"):
        PecaDoc.model_validate(_doc([SKETCH, BODY, fillet]))
    with pytest.raises(ValidationError, match="tem que ser um esboço"):
        PecaDoc.model_validate(_doc([SKETCH, BODY, {**BODY, "id": "c2", "sketch": "corpo"}]))


def test_only_sketches_is_refused():
    with pytest.raises(ValidationError, match="só tem esboços"):
        PecaDoc.model_validate(_doc([SKETCH]))


def test_edges_are_selected_by_rule_never_by_index():
    for edges in (0, [0, 3], {"indice": 7}, {}, "primeira"):
        fillet = {"id": "f", "op": "filete", "target": "corpo", "edges": edges, "r": "1 mm"}
        with pytest.raises(ValidationError):
            PecaDoc.model_validate(_doc([SKETCH, BODY, fillet]))
    for edges in ("todas", {"paralelas_a": "Z"}, {"de": "corpo", "da_face": "+Z"}):
        fillet = {"id": "f", "op": "filete", "target": "corpo", "edges": edges, "r": "1 mm"}
        PecaDoc.model_validate(_doc([SKETCH, BODY, fillet]))


def test_face_direction_is_one_of_six():
    hole = {"id": "h", "op": "furo", "kind": "passante", "d": "3 mm"}
    for direction in ("Z", "cima", 2):
        with pytest.raises(ValidationError):
            PecaDoc.model_validate(
                _doc([SKETCH, BODY, {**hole, "on": {"face_de": "corpo", "direcao": direction}}])
            )


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"kind": "passante"}, "passante exige d"),
        ({"kind": "passante", "d": "3 mm", "depth": "2 mm"}, "não aceita depth"),
        ({"kind": "cego", "d": "3 mm"}, "cego exige depth"),
        ({"kind": "escareado", "d": "3 mm"}, "escareado exige head_d"),
        ({"kind": "rosca"}, "rosca exige thread"),
        ({"kind": "rosca", "thread": "M3", "d": "3 mm"}, "não aceita d"),
        ({"kind": "rosca", "thread": "3/8"}, "thread"),
        ({"kind": "passante", "d": "3 mm", "pattern": {}}, "circular ou linear"),
    ],
)
def test_hole_fields_per_kind(fields, message):
    hole = {"id": "h", "op": "furo", "on": {"face_de": "corpo", "direcao": "+Z"}, **fields}
    with pytest.raises(ValidationError, match=message):
        PecaDoc.model_validate(_doc([SKETCH, BODY, hole]))


def test_entity_has_exactly_one_key():
    two = {"circulo": {"d": "1 mm"}, "retangulo": {"w": "1 mm", "h": "1 mm"}}
    for entity in ({}, two):
        with pytest.raises(ValidationError, match="exatamente uma chave"):
            PecaDoc.model_validate(_doc([{**SKETCH, "entities": [entity]}, BODY]))


def test_param_with_unit_name_is_refused():
    with pytest.raises(ValidationError, match="nome de unidade"):
        PecaDoc.model_validate(_doc([SKETCH, BODY], params={"mm": "3 mm"}))


def test_mount_without_source_is_refused():
    mount = {
        "name": "furo",
        "type": "face",
        "at": {"xyz": [0, 0, 5], "confidence": "estimado", "source": {}},
    }
    with pytest.raises(ValidationError, match=r"source\.note"):
        PecaDoc.model_validate(_doc([SKETCH, BODY], mounts=[mount]))


# --- Kernel ausente -----------------------------------------------------------


def test_missing_extra_message(monkeypatch):
    # None em sys.modules faz o import falhar como modulo nao instalado.
    monkeypatch.setitem(sys.modules, "build123d", None)
    with pytest.raises(KernelUnavailableError, match="extra `cad`"):
        load_kernel()


def test_long_path_dll_message(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "build123d":
            raise ImportError(
                "DLL load failed while importing OCP: The filename or extension is too long."
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "build123d", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(KernelUnavailableError, match="UV_PROJECT_ENVIRONMENT"):
        load_kernel()


def test_package_import_does_not_load_the_kernel():
    """`import bancada.cad` nao pode puxar o build123d (o extra e opcional)."""
    import subprocess

    code = "import sys, bancada.cad; sys.exit(1 if 'build123d' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
