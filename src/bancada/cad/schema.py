"""Documento da peca construida na oficina (`*.peca.yaml`).

A peca e uma lista ordenada de features. Cada feature tem um id unico e so pode
citar features que vieram antes. Ha dois tipos de resultado:

- esboco: uma regiao plana (nao e solido);
- todas as outras: um solido, guardado sob o id da feature e nunca alterado depois.

Uma feature que modifica (furo, filete, chanfro, casca, subtracao) le o solido de
outra feature e grava um solido novo sob o proprio id. Quem vier depois e quiser o
resultado com o furo tem que citar o id do furo, nao o do corpo original. O solido
final da peca e o da ultima feature que nao e esboco.

Cotas sao expressoes com unidade (bancada.cad.expr), sempre texto. A dimensao de
cada uma e conferida na construcao (bancada.cad.build), que sabe dizer em qual
feature esta o erro.

Selecao de faces e arestas so por regra, nunca por indice:

- face: `{face_de: <feature>, direcao: +Z}`: a face plana do solido da feature cuja
  normal aponta exatamente para a direcao; havendo mais de uma, a mais distante
  nessa direcao.
- arestas: "todas" ou a combinacao (E logico) de `de` (arestas criadas por uma
  feature), `paralelas_a` (retas paralelas a um eixo) e `da_face` (as que contornam
  a face voltada para uma direcao).

Limite conhecido: nao ha como escolher uma aresta solta com o mouse; a tela tem que
traduzir o clique para a regra mais proxima.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from bancada.cad.expr import ExprError, check_param_name
from bancada.parts.geometry import MountPoint, unique_names

PECA_SUFFIX = ".peca.yaml"

_ID = r"^[a-z][a-z0-9_]*$"


def _expr_text(v: object) -> object:
    # Numero solto do YAML (n: 6) vira texto; a dimensao e conferida na construcao.
    if isinstance(v, bool):
        raise ValueError("expressão não pode ser verdadeiro/falso")
    if isinstance(v, int | float):
        return repr(v)
    return v


Expr = Annotated[str, BeforeValidator(_expr_text), Field(min_length=1, max_length=200)]
FeatureId = Annotated[str, Field(pattern=_ID)]
Direction = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
AxisName = Literal["X", "Y", "Z"]
Point2 = tuple[Expr, Expr]
Point3 = tuple[Expr, Expr, Expr]

_ZERO2: Point2 = ("0 mm", "0 mm")
_ZERO3: Point3 = ("0 mm", "0 mm", "0 mm")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FaceRef(_Strict):
    """Face escolhida por regra: a face plana de `face_de` voltada para `direcao`."""

    face_de: FeatureId
    direcao: Direction


class EdgeRule(_Strict):
    """Arestas escolhidas por regra. Os criterios informados valem juntos (E)."""

    # Arestas criadas pela feature: as que existem no solido dela e nao existiam nos
    # solidos que ela leu. Para extrudar e revolucionar, sao todas as do solido.
    de: FeatureId | None = None
    # Arestas retas paralelas a um eixo do referencial da peca.
    paralelas_a: AxisName | None = None
    # Arestas que contornam a face plana voltada para a direcao.
    da_face: Direction | None = None

    @model_validator(mode="after")
    def _some_rule(self) -> EdgeRule:
        if self.de is None and self.paralelas_a is None and self.da_face is None:
            raise ValueError(
                "regra de arestas vazia: informe de, paralelas_a ou da_face, ou escreva 'todas'"
            )
        return self


EdgeSelection = Literal["todas"] | EdgeRule


# --- Entidades do esboco -------------------------------------------------------
# Coordenadas no referencial 2D do plano do esboco (ver build.py, "Planos").


class Retangulo(_Strict):
    w: Expr
    h: Expr
    center: Point2 = _ZERO2
    # subtrair: abre um vazio na regiao ja desenhada (um rasgo, um anel).
    mode: Literal["somar", "subtrair"] = "somar"


class Circulo(_Strict):
    d: Expr
    center: Point2 = _ZERO2
    mode: Literal["somar", "subtrair"] = "somar"


class Linha(_Strict):
    start: Point2
    end: Point2


class Arco(_Strict):
    """Arco por tres pontos: comeca em `start`, passa por `through`, termina em `end`."""

    start: Point2
    through: Point2
    end: Point2


class Entity(_Strict):
    """Uma entidade, escrita como `{retangulo: {...}}`. Exatamente uma chave.

    Linhas e arcos de um esboco formam, na ordem em que aparecem, um unico contorno
    fechado: o fim de cada um e o comeco do seguinte, e o ultimo fecha no primeiro.
    """

    retangulo: Retangulo | None = None
    circulo: Circulo | None = None
    linha: Linha | None = None
    arco: Arco | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Entity:
        given = [k for k in ("retangulo", "circulo", "linha", "arco") if getattr(self, k)]
        if len(given) != 1:
            raise ValueError(
                "cada entidade do esboço tem exatamente uma chave: retangulo, circulo, "
                "linha ou arco"
            )
        return self


# --- Features --------------------------------------------------------------------


class Esboco(_Strict):
    id: FeatureId
    op: Literal["esboco"]
    plane: Literal["XY", "XZ", "YZ"] | FaceRef
    # Deslocamento do plano ao longo da sua normal.
    offset: Expr = "0 mm"
    entities: list[Entity] = Field(min_length=1)


class Extrudar(_Strict):
    id: FeatureId
    op: Literal["extrudar"]
    sketch: FeatureId
    distance: Expr
    # Sentido: ao longo da normal do plano do esboco; reverse inverte; symmetric
    # extruda `distance` para cada lado (espessura total 2 * distance).
    reverse: bool = False
    symmetric: bool = False


class Revolucionar(_Strict):
    id: FeatureId
    op: Literal["revolucionar"]
    sketch: FeatureId
    # Eixo de revolucao: o eixo X ou Y do referencial 2D do esboco, passando pela
    # origem do esboco. O perfil nao pode cruzar o eixo.
    axis: Literal["X", "Y"]
    angle: Expr = "360 deg"


class PatternCircular(_Strict):
    n: int = Field(ge=1)
    # Diametro do circulo de furos. O primeiro furo fica em +X do referencial da
    # face, girado de `start`.
    d: Expr
    start: Expr = "0 deg"


class PatternLinear(_Strict):
    n: int = Field(ge=1)
    step: Point2


class HolePattern(_Strict):
    circular: PatternCircular | None = None
    linear: PatternLinear | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> HolePattern:
        if (self.circular is None) == (self.linear is None):
            raise ValueError("pattern do furo: informe circular ou linear (um dos dois)")
        return self


class Furo(_Strict):
    """Furo cilindrico, perpendicular a face escolhida, entrando no material.

    kind:
    - passante: atravessa a peca; exige d.
    - cego: fundo plano na profundidade depth; exige d e depth.
    - escareado: passante (ou cego, com depth) com rebaixo conico na entrada; exige
      d, head_d (diametro maior do cone) e usa head_angle (angulo total do cone).
    - rosca: furo liso no diametro da broca para a rosca M informada em thread
      (tabela em build.py). A rosca em si nao e modelada.
    """

    id: FeatureId
    op: Literal["furo"]
    on: FaceRef
    # Posicao no referencial 2D da face (origem no centroide da face).
    at: Point2 = _ZERO2
    pattern: HolePattern | None = None
    kind: Literal["passante", "cego", "escareado", "rosca"]
    d: Expr | None = None
    depth: Expr | None = None
    head_d: Expr | None = None
    head_angle: Expr = "90 deg"
    thread: str | None = Field(default=None, pattern=r"^M\d+(\.\d+)?$")

    @model_validator(mode="before")
    @classmethod
    def _yaml_on_key(cls, data: object) -> object:
        # O YAML 1.1 (PyYAML) le a chave `on` sem aspas como o booleano True. O
        # exemplo do ARCHITECTURE.md escreve `on:` sem aspas, entao a chave True e
        # aceita aqui como "on".
        if isinstance(data, dict) and True in data and "on" not in data:
            return {("on" if k is True else k): v for k, v in data.items()}
        return data

    @model_validator(mode="after")
    def _fields_for_kind(self) -> Furo:
        def need(*names: str) -> None:
            missing = [n for n in names if getattr(self, n) is None]
            if missing:
                raise ValueError(f"furo '{self.id}': {self.kind} exige {', '.join(missing)}")

        def forbid(*names: str) -> None:
            extra = [n for n in names if getattr(self, n) is not None]
            if extra:
                raise ValueError(f"furo '{self.id}': {self.kind} não aceita {', '.join(extra)}")

        if self.kind == "passante":
            need("d")
            forbid("depth", "head_d", "thread")
        elif self.kind == "cego":
            need("d", "depth")
            forbid("head_d", "thread")
        elif self.kind == "escareado":
            need("d", "head_d")
            forbid("thread")
        else:
            need("thread")
            forbid("d", "head_d")
        return self


class Filete(_Strict):
    id: FeatureId
    op: Literal["filete"]
    target: FeatureId
    edges: EdgeSelection
    r: Expr


class Chanfro(_Strict):
    id: FeatureId
    op: Literal["chanfro"]
    target: FeatureId
    edges: EdgeSelection
    # Cateto do chanfro (igual nas duas faces).
    c: Expr


class Casca(_Strict):
    """Esvazia o solido deixando parede de espessura `thickness` para dentro."""

    id: FeatureId
    op: Literal["casca"]
    target: FeatureId
    thickness: Expr
    # Faces removidas (aberturas), cada uma pela direcao para onde esta voltada.
    # Lista vazia: peca oca e fechada.
    open: list[Direction] = []


class PadraoLinear(_Strict):
    """n copias do solido `of`, a copia i deslocada de i * step. O resultado e a
    uniao das copias (que pode depois entrar numa uniao ou numa subtracao)."""

    id: FeatureId
    op: Literal["padrao_linear"]
    of: FeatureId
    n: int = Field(ge=1)
    step: Point3


class PadraoCircular(_Strict):
    """n copias do solido `of`, a copia i girada de i * angle / n em torno de um
    eixo paralelo a `axis` que passa por `center`."""

    id: FeatureId
    op: Literal["padrao_circular"]
    of: FeatureId
    n: int = Field(ge=1)
    axis: AxisName
    center: Point3 = _ZERO3
    angle: Expr = "360 deg"


class Uniao(_Strict):
    id: FeatureId
    op: Literal["uniao"]
    of: list[FeatureId] = Field(min_length=2)


class Subtracao(_Strict):
    id: FeatureId
    op: Literal["subtracao"]
    target: FeatureId
    tools: list[FeatureId] = Field(min_length=1)


Feature = Annotated[
    Esboco
    | Extrudar
    | Revolucionar
    | Furo
    | Filete
    | Chanfro
    | Casca
    | PadraoLinear
    | PadraoCircular
    | Uniao
    | Subtracao,
    Field(discriminator="op"),
]


def feature_refs(f: BaseModel) -> tuple[list[str], list[str]]:
    """(esbocos citados, solidos citados) por uma feature."""
    sketches: list[str] = []
    solids: list[str] = []
    if isinstance(f, Esboco):
        if isinstance(f.plane, FaceRef):
            solids.append(f.plane.face_de)
    elif isinstance(f, Extrudar | Revolucionar):
        sketches.append(f.sketch)
    elif isinstance(f, Furo):
        solids.append(f.on.face_de)
    elif isinstance(f, Filete | Chanfro):
        solids.append(f.target)
        if isinstance(f.edges, EdgeRule) and f.edges.de is not None:
            solids.append(f.edges.de)
    elif isinstance(f, Casca):
        solids.append(f.target)
    elif isinstance(f, PadraoLinear | PadraoCircular):
        solids.append(f.of)
    elif isinstance(f, Uniao):
        solids.extend(f.of)
    elif isinstance(f, Subtracao):
        solids.append(f.target)
        solids.extend(f.tools)
    return sketches, solids


class PecaDoc(_Strict):
    """O arquivo `*.peca.yaml`."""

    schema_version: Literal[1] = 1
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*$")
    # Id de uma peca da categoria material da biblioteca; a densidade vem dela.
    material: str = Field(min_length=1)
    params: dict[str, Expr] = {}
    features: list[Feature] = Field(min_length=1)
    # Pontos de fixacao da peca construida, no referencial da peca (o mesmo das
    # features). Entram no encaixe como os de qualquer peca da biblioteca.
    mounts: list[MountPoint] = []

    @model_validator(mode="after")
    def _consistent(self) -> PecaDoc:
        for name in self.params:
            try:
                check_param_name(name)
            except ExprError as exc:
                raise ValueError(str(exc)) from exc
        unique_names(self.mounts, "pontos de fixacao")
        kind: dict[str, str] = {}
        for f in self.features:
            if f.id in kind:
                raise ValueError(f"feature com id repetido: '{f.id}'")
            sketches, solids = feature_refs(f)
            for ref in sketches:
                if kind.get(ref) != "esboco":
                    raise ValueError(
                        f"feature '{f.id}': '{ref}' tem que ser um esboço declarado antes"
                    )
            for ref in solids:
                if ref not in kind:
                    raise ValueError(f"feature '{f.id}': cita '{ref}', que não foi declarada antes")
                if kind[ref] == "esboco":
                    raise ValueError(
                        f"feature '{f.id}': '{ref}' é um esboço; aqui vai uma feature sólida"
                    )
            kind[f.id] = "esboco" if isinstance(f, Esboco) else "solido"
        if "solido" not in kind.values():
            raise ValueError("a peça só tem esboços: falta uma feature que gere sólido")
        return self

    @property
    def final_feature(self) -> str:
        """Id da feature cujo solido e a peca: a ultima que nao e esboco."""
        return next(f.id for f in reversed(self.features) if not isinstance(f, Esboco))


def load_peca(path: Path) -> PecaDoc:
    """Le e valida um arquivo de peca. Erros de schema saem como ValidationError."""
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return PecaDoc.model_validate(data)
