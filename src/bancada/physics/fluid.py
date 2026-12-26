"""Forcas de fluido (agua e vento) calculadas em Python e escritas em
`data.xfrc_applied` a cada passo.

Por que nao o fluido nativo do MuJoCo (option density / viscosity / wind): ele
preenche o espaco inteiro (nao tem superficie livre, entao nao existe corpo
parcialmente submerso) e nao tem empuxo. Medido em tests/test_world_fluid.py:
uma esfera parada com a densidade do meio cai com aceleracao g no modelo nativo.
Sem empuxo e sem linha d'agua o criterio da Fase 7 (Arquimedes) nao fecha, por
isso o calculo e feito aqui. O arrasto nativo tambem usa uma caixa equivalente
de inercia ou elipsoides com coeficientes proprios, mais dificeis de auditar do
que a formula abaixo.

O que e calculado, por geom de cada corpo movel:

1. Empuxo (Arquimedes): F = rho * g * V_submerso, para cima, aplicado no
   centroide do volume submerso (centro de empuxo). V_submerso e exato para
   esfera (calota), caixa e malha fechada (poliedro cortado pelo plano da agua)
   e aproximado para cilindro parcialmente submerso (prisma de CYLINDER_SIDES
   lados de mesma area; ver _cylinder_triangles).
2. Arrasto quadratico: F = -1/2 * rho * Cd * A * |v_rel| * v_rel, com
   v_rel = velocidade do ponto do corpo menos a do fluido (equacao do arrasto;
   NASA Glenn, "The Drag Equation",
   www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation). A e a area
   projetada na direcao do escoamento, calculada da geometria, ou a area de
   referencia informada.
3. Arrasto linear opcional (so na agua, quando o cenario informa a viscosidade):
   lei de Stokes, F = -6 * pi * mu * r * v_rel (Stokes, 1851), com r = raio da
   esfera de mesmo volume. E o mesmo que Cd = 24 / Re com area pi r^2, a forma
   dada em Morrison, "Data Correlation for Drag Coefficient for Sphere", 2013,
   p. 1. Exata so para esfera com numero de Reynolds bem menor que 1.

O que NAO e modelado, e vale como limite de qualquer resultado com fluido:
- massa adicionada: a aceleracao de um corpo na agua sai maior que a real (para
  esfera a massa adicionada e metade da massa de agua deslocada). Equilibrio,
  linha d'agua e velocidade terminal nao dependem dela;
- arrasto de rotacao: um corpo girando na agua nao e freado pelo fluido;
- sustentacao, ondas, esteira e interferencia entre corpos;
- em corpo parcialmente submerso, a area de arrasto e a area projetada do corpo
  inteiro vezes a fracao de volume submersa (aproximacao);
- empuxo do ar: nao entra (a massa pesada em balanca, no ar, ja o desconta);
- geoms que se sobrepoem (uma roda entrando no chassi) contam o volume da
  intersecao duas vezes: o empuxo sai maior nessa parcela.

O calculo nao guarda estado: `apply` so le `model` e `data` e escreve
`data.xfrc_applied` nas linhas dos corpos que tem geom no fluido.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from bancada.physics.propeller import Propeller, PropellerSpec, bind, propeller_wrench
from bancada.scenario.schema import Scenario, Water, WaterFluid, Wind, WindFluid
from bancada.scenario.worlds import OBJECT_BODY_PREFIX

# Coeficiente de arrasto por forma, usado quando nem o corpo nem o cenario
# informam outro. Valores medidos em escoamento subcritico, com a area projetada
# como referencia. Lidos em 2026-12-24 nestas paginas:
#   [H] Hoerner, "Fluid-Dynamic Drag", p. 3-17, tabela de corpos com Reynolds de
#       1e4 a 1e6, na reproducao do MIT OpenCourseWare (o livro nao foi aberto):
#       ocw.mit.edu/courses/16-01-unified-engineering-i-ii-iii-iv-fall-2005-spring-2006/
#       82ead7bc6972d5853b81a6686156f474_f10drag_sp.pdf
#   [G] Gowen e Perkins, NACA TN 2960, 1953:
#       ntrs.nasa.gov/api/citations/19930084018/downloads/19930084018.pdf
# - esfera: 0,47 [H]. A correlacao de Morrison (2013) sobre os dados de
#   Schlichting da de 0,39 a 0,43 entre Re 1e4 e 1e5, entao 0,47 fica de 10% a 20%
#   acima dela (tests/test_world_fluid.py). Acima de Re 2e5 o arrasto despenca
#   (crise do arrasto) e este valor nao vale;
# - caixa: 1,05 [H], um cubo ensaiado apoiado no piso do tunel de vento. A mesma
#   tabela traz outro cubo, em outra orientacao, com 0,80. Usado aqui em qualquer
#   orientacao e proporcao;
# - cilindro: 1,2 [G, p. 7], cilindro longo em escoamento transversal, abaixo de
#   Re 2e5. [H] da 1,17. Cilindro curto tem menos ([G], p. 9 e fig. 8), entao o
#   padrao superestima o arrasto de uma roda; quanto, nao foi conferido.
# Sao estimativas de forma, nao medidas do corpo: quem precisa do numero certo
# informa o Cd do corpo (DragSpec ou drag_coefficient do objeto).
# Malha nao tem constante: sem Cd informado, from_scenario recusa.
DEFAULT_DRAG_COEFFICIENT = {"sphere": 0.47, "box": 1.05, "cylinder": 1.2}

# Lados do prisma que representa o cilindro no corte pela agua. O raio do
# prisma e aumentado para a area da base ser igual a do circulo, entao o volume
# total e o volume de um cilindro de eixo vertical parcialmente submerso sao
# exatos. Para cilindro deitado, o erro medido do volume submerso com 48 lados
# fica abaixo de 0,005% do volume total (tests/test_world_fluid.py).
CYLINDER_SIDES = 48


class FluidError(ValueError):
    pass


@dataclass(frozen=True)
class DragSpec:
    """Arrasto proprio de um corpo: Cd e, se quiser, a area de referencia fixa.
    Sem area, usa a area projetada da geometria na direcao do escoamento."""

    cd: float | None = None
    area: float | None = None


def drag_overrides(robot) -> dict[str, DragSpec]:
    """Arrasto proprio dos corpos do robo, para passar a FluidModel.from_scenario.

    Le de cada corpo os campos opcionais `drag_coefficient` e `reference_area`
    (Quantity, com fonte). Corpo sem esses campos fica com a constante da forma.
    """
    found: dict[str, DragSpec] = {}
    for body in robot.bodies:
        cd = getattr(body, "drag_coefficient", None)
        area = getattr(body, "reference_area", None)
        if cd is not None or area is not None:
            found[body.name] = DragSpec(
                cd=cd.si if cd is not None else None, area=area.si if area is not None else None
            )
    return found


@dataclass(frozen=True)
class WaterParams:
    level: float
    density: float
    velocity: np.ndarray
    viscosity: float
    cd: dict[str, float]


@dataclass(frozen=True)
class WindParams:
    velocity: np.ndarray
    density: float
    cd: dict[str, float]


@dataclass(frozen=True)
class FluidGeom:
    """Um geom de corpo movel, com o que o calculo precisa dele."""

    geom_id: int
    body_id: int
    shape: str  # sphere, box, cylinder, mesh
    size: tuple[float, ...]  # sphere: (r,); box: lados inteiros; cylinder: (r, comprimento)
    volume: float
    # Triangulos da superficie fechada no referencial do geom, (T, 3, 3), com a
    # normal para fora. None para esfera (formula fechada).
    triangles: np.ndarray | None
    drag: DragSpec
    tree_mass: float


@dataclass
class FluidReport:
    """O que `apply` aplicou neste passo (somas no mundo, em SI)."""

    buoyancy: np.ndarray = field(default_factory=lambda: np.zeros(3))
    drag: np.ndarray = field(default_factory=lambda: np.zeros(3))
    thrust: np.ndarray = field(default_factory=lambda: np.zeros(3))
    submerged_volume: float = 0.0
    # Maior valor de dt * |F_arrasto| / (m * |v_rel|) entre os geoms. O arrasto e
    # integrado de forma explicita: acima de 1 a forca inverteria a velocidade
    # relativa num passo, e ela e limitada (drag_limited). Um resultado com
    # drag_limited verdadeiro nao e valido: reduza o passo.
    stability: float = 0.0
    drag_limited: bool = False


# --- geometria ---


def sphere_cap(radius: float, depth: float) -> tuple[float, float]:
    """Volume da calota de altura `depth` (medida do ponto mais baixo da esfera)
    e distancia do centroide da calota ao centro da esfera.

    V = pi * h^2 * (3 r - h) / 3; centroide a 3 (2 r - h)^2 / (4 (3 r - h)) do
    centro (formulas da calota esferica; Weisstein, "Spherical Cap", MathWorld).
    """
    h = min(max(depth, 0.0), 2 * radius)
    if h == 0.0:
        return 0.0, radius
    volume = math.pi * h * h * (3 * radius - h) / 3
    return volume, 3 * (2 * radius - h) ** 2 / (4 * (3 * radius - h))


def _box_triangles(size: tuple[float, float, float]) -> np.ndarray:
    hx, hy, hz = (s / 2 for s in size)
    v = np.array(
        [[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    )
    # Indices: bit 2 = x, bit 1 = y, bit 0 = z. Faces com a normal para fora.
    quads = [
        (4, 6, 7, 5),  # +x
        (0, 1, 3, 2),  # -x
        (2, 3, 7, 6),  # +y
        (0, 4, 5, 1),  # -y
        (1, 5, 7, 3),  # +z
        (0, 2, 6, 4),  # -z
    ]
    tris = []
    for a, b, c, d in quads:
        tris.append((v[a], v[b], v[c]))
        tris.append((v[a], v[c], v[d]))
    return np.array(tris)


def _cylinder_triangles(radius: float, length: float, sides: int = CYLINDER_SIDES) -> np.ndarray:
    """Prisma regular de `sides` lados, eixo em z. O raio dos vertices e tal que a
    area do poligono e pi * r^2: area = (n / 2) * R^2 * sen(2 pi / n)."""
    big = radius * math.sqrt(2 * math.pi / (sides * math.sin(2 * math.pi / sides)))
    ang = 2 * math.pi * np.arange(sides) / sides
    ring = np.stack([big * np.cos(ang), big * np.sin(ang)], axis=1)
    h = length / 2
    top_c, bot_c = np.array([0.0, 0.0, h]), np.array([0.0, 0.0, -h])
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        a0, a1 = np.array([*ring[i], -h]), np.array([*ring[j], -h])
        b0, b1 = np.array([*ring[i], h]), np.array([*ring[j], h])
        tris += [(a0, a1, b1), (a0, b1, b0), (top_c, b0, b1), (bot_c, a1, a0)]
    return np.array(tris)


def _signed_volume(tris: np.ndarray) -> float:
    """Volume de uma superficie fechada de triangulos (teorema da divergencia):
    soma de a . (b x c) / 6. Positivo se as normais apontam para fora."""
    return float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6)


def _mesh_triangles(model: mujoco.MjModel, geom_id: int, name: str) -> np.ndarray:
    mesh = int(model.geom_dataid[geom_id])
    v0, nv = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    f0, nf = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
    faces = np.asarray(model.mesh_face[f0 : f0 + nf])
    verts = np.asarray(model.mesh_vert[v0 : v0 + nv], dtype=float)
    # Fechada: cada aresta aparece uma vez em cada sentido.
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    forward = {(int(a), int(b)) for a, b in edges}
    if len(forward) != len(edges) or any((b, a) not in forward for a, b in forward):
        raise FluidError(
            f"corpo '{name}': a malha não é fechada (ou tem faces com orientação "
            "inconsistente); não dá para calcular o volume submerso"
        )
    tris = verts[faces]
    if _signed_volume(tris) < 0:
        tris = tris[:, ::-1]
    return tris


def submerged_volume(tris: np.ndarray, level: float) -> tuple[float, np.ndarray]:
    """Volume e centroide da parte de uma superficie fechada abaixo de z = level.

    `tris` (T, 3, 3) em coordenadas do mundo, normais para fora. Cada triangulo
    e cortado pelo plano; a parte de baixo forma um tetraedro (ou dois) com um
    ponto P do proprio plano. A soma dos volumes com sinal e o volume submerso
    (teorema da divergencia: a tampa no plano de corte passa por P e nao
    contribui). Exato para qualquer poliedro fechado, convexo ou nao.
    """
    s = tris[:, :, 2] - level
    below = s < 0
    count = below.sum(axis=1)
    p = np.array([tris[:, :, 0].mean(), tris[:, :, 1].mean(), level])
    parts = [tris[count == 3]]

    def rolled(mask: np.ndarray, lone: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Roda os vertices para o vertice isolado ficar na posicao 0.
        idx = (np.argmax(lone[mask], axis=1)[:, None] + np.arange(3)) % 3
        rows = np.arange(idx.shape[0])[:, None]
        return tris[mask][rows, idx], s[mask][rows, idx]

    one = count == 1
    if one.any():
        t, d = rolled(one, below)
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab = a + (b - a) * (d[:, 0] / (d[:, 0] - d[:, 1]))[:, None]
        ac = a + (c - a) * (d[:, 0] / (d[:, 0] - d[:, 2]))[:, None]
        parts.append(np.stack([a, ab, ac], axis=1))
    two = count == 2
    if two.any():
        t, d = rolled(two, ~below)
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab = a + (b - a) * (d[:, 0] / (d[:, 0] - d[:, 1]))[:, None]
        ca = a + (c - a) * (d[:, 0] / (d[:, 0] - d[:, 2]))[:, None]
        parts.append(np.stack([ab, b, c], axis=1))
        parts.append(np.stack([ab, c, ca], axis=1))
    clipped = np.concatenate(parts) - p
    vols = np.einsum("ij,ij->i", clipped[:, 0], np.cross(clipped[:, 1], clipped[:, 2])) / 6
    volume = float(vols.sum())
    if volume <= 0.0:
        return 0.0, p
    # Centroide de um tetraedro com um vertice na origem: soma dos outros tres / 4.
    centroid = (vols[:, None] * clipped.sum(axis=1) / 4).sum(axis=0) / volume + p
    return volume, centroid


def projected_area(geom: FluidGeom, direction_local: np.ndarray) -> float:
    """Area da sombra do geom na direcao (unitaria, no referencial do geom) do
    escoamento. Esfera: pi r^2. Caixa: soma de |u_i| vezes a area da face normal
    ao eixo i. Cilindro (eixo z): tampa pi r^2 |u_z| mais lateral
    2 r L sqrt(1 - u_z^2). Malha: metade da soma de |n . u| * area das faces
    (exata para malha convexa; superestima em malha com reentrancia)."""
    u = np.abs(direction_local)
    if geom.shape == "sphere":
        return math.pi * geom.size[0] ** 2
    if geom.shape == "box":
        a, b, c = geom.size
        return float(u[0] * b * c + u[1] * a * c + u[2] * a * b)
    if geom.shape == "cylinder":
        r, length = geom.size
        return float(math.pi * r * r * u[2] + 2 * r * length * math.sqrt(max(0.0, 1 - u[2] ** 2)))
    t = geom.triangles
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2
    return float(np.abs(normals @ direction_local).sum() / 2)


# --- modelo ---


def _water_params(w: WaterFluid) -> WaterParams:
    return WaterParams(
        level=w.level,
        density=w.density.si,
        velocity=np.array(w.current, dtype=float),
        viscosity=w.viscosity.si if w.viscosity is not None else 0.0,
        cd={k: v.si for k, v in w.drag_coefficients.items()},
    )


def _wind_params(w: WindFluid) -> WindParams:
    return WindParams(
        velocity=np.array(w.velocity, dtype=float),
        density=w.air_density.si,
        cd={k: v.si for k, v in w.drag_coefficients.items()},
    )


@dataclass
class FluidModel:
    water: WaterParams | None
    wind: WindParams | None
    gravity: float
    geoms: list[FluidGeom]
    # Avisos que o leitor do resultado precisa ver (o coordenador repassa a Trace.notes).
    notes: list[str] = field(default_factory=list)
    # Helices do robo (physics/propeller.py). So empurram na agua.
    propellers: list[Propeller] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return self.water is not None or self.wind is not None

    @classmethod
    def from_scenario(
        cls,
        scenario: Scenario,
        model: mujoco.MjModel,
        *,
        overrides: dict[str, DragSpec] | None = None,
        geom_names: list[str] | None = None,
        propellers: list[PropellerSpec] | None = None,
    ) -> FluidModel:
        """Le agua e vento do cenario e lista os geoms do modelo que sentem o fluido.

        `geom_names`: os geoms que representam o volume do robo (no robo compilado,
        o geom de cada corpo tem o nome do corpo). Os objetos soltos do cenario
        entram sempre. E o modo recomendado: quem compila sabe quais geoms sao
        volume e quais sao so massa (pecas montadas) ou so colisao (cascos convexos
        de uma peca da oficina, que repetem o volume da malha).

        Sem `geom_names` entram os geoms de todo corpo movel (os do corpo 0, o
        mundo, ficam fora), menos os sem colisao (contype = 0 e conaffinity = 0),
        que no robo compilado sao as esferas de massa das pecas montadas.

        `overrides` da o arrasto proprio por nome de corpo (ver drag_overrides).
        `propellers` sao as helices do robo (ver propeller.propeller_specs).
        """
        world = scenario.world
        water = wind = None
        if isinstance(world, Water):
            water = _water_params(world)
        elif getattr(world, "water", None) is not None:
            water = _water_params(world.water)
        if isinstance(world, Wind):
            wind = _wind_params(world)
        elif getattr(world, "wind", None) is not None:
            wind = _wind_params(world.wind)
        fluid = cls(water=water, wind=wind, gravity=float(scenario.gravity), geoms=[])
        if not fluid.active:
            return fluid

        specs = dict(overrides or {})
        objects = list(getattr(world, "objects", []))
        for obj in objects:
            if obj.drag_coefficient is not None or obj.reference_area is not None:
                specs.setdefault(
                    OBJECT_BODY_PREFIX + obj.name,
                    DragSpec(
                        cd=obj.drag_coefficient.si if obj.drag_coefficient is not None else None,
                        area=obj.reference_area.si if obj.reference_area is not None else None,
                    ),
                )
        if geom_names is None:
            chosen = [
                g
                for g in range(model.ngeom)
                if model.geom_bodyid[g] != 0
                and not (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0)
            ]
        else:
            wanted = [*geom_names, *(OBJECT_BODY_PREFIX + o.name for o in objects)]
            chosen = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in wanted]
            missing = [n for n, g in zip(wanted, chosen, strict=True) if g < 0]
            if missing:
                raise FluidError(f"geoms que não existem no modelo: {', '.join(missing)}")
        for g in chosen:
            body = int(model.geom_bodyid[g])
            if body == 0:
                raise FluidError("geom do mundo (corpo fixo) não recebe força de fluido")
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or f"corpo {body}"
            kind = int(model.geom_type[g])
            size = model.geom_size[g]
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                shape, dims, tris = "sphere", (float(size[0]),), None
                volume = 4 / 3 * math.pi * size[0] ** 3
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                shape, dims = "box", tuple(float(2 * s) for s in size)
                tris = _box_triangles(dims)
                volume = dims[0] * dims[1] * dims[2]
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                shape, dims = "cylinder", (float(size[0]), float(2 * size[1]))
                tris = _cylinder_triangles(*dims)
                volume = math.pi * dims[0] ** 2 * dims[1]
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                shape, dims = "mesh", ()
                tris = _mesh_triangles(model, g, name)
                volume = _signed_volume(tris)
            else:
                raise FluidError(
                    f"corpo '{name}': forma de geom sem cálculo de fluido (só esfera, caixa, "
                    "cilindro e malha fechada); sem isso o empuxo sairia errado"
                )
            spec = specs.get(name, DragSpec())
            if spec.cd is None and shape == "mesh":
                media = [m for m in (water, wind) if m is not None]
                if any("mesh" not in m.cd for m in media):
                    raise FluidError(
                        f"corpo '{name}': malha não tem coeficiente de arrasto padrão; informe "
                        "o Cd do corpo ou drag_coefficients.mesh no cenário"
                    )
            fluid.geoms.append(
                FluidGeom(
                    geom_id=g,
                    body_id=body,
                    shape=shape,
                    size=dims,
                    volume=float(volume),
                    triangles=tris,
                    drag=spec,
                    tree_mass=float(model.body_subtreemass[model.body_rootid[body]]),
                )
            )
        fluid.notes.append(
            "forças de fluido: empuxo de Arquimedes e arrasto por forma; sem massa adicionada, "
            "sem arrasto de rotação e sem sustentação, então aceleração e giro dentro do "
            "fluido não são válidos (equilíbrio, linha d'água e velocidade terminal são)"
        )
        if any(g.drag.cd is None for g in fluid.geoms):
            fluid.notes.append(
                "coeficiente de arrasto de tabela por forma (esfera, caixa, cilindro), não "
                "medido no corpo: força de arrasto é estimativa"
            )
        if propellers and water is not None:
            fluid.propellers = bind(propellers, model)
            fluid.notes.append(
                "hélice pelo modelo de águas abertas (K_T e K_Q em reta com o avanço): sem "
                "efeito da parede do cano, da esteira do casco e de uma hélice sobre a outra"
            )
            if any(p.jt is None or p.jq is None for p in propellers):
                fluid.notes.append(
                    "hélice com coeficiente constante, de tração estática: com o robô andando "
                    "o empuxo e o torque saem maiores que os reais"
                )
        return fluid

    def _cd(self, geom: FluidGeom, medium_cd: dict[str, float]) -> float:
        if geom.drag.cd is not None:
            return geom.drag.cd
        if geom.shape in medium_cd:
            return medium_cd[geom.shape]
        return DEFAULT_DRAG_COEFFICIENT[geom.shape]

    def _quadratic(self, geom, mat, v_rel, density, cd) -> np.ndarray:
        speed = float(np.linalg.norm(v_rel))
        if speed == 0.0 or cd == 0.0:
            return np.zeros(3)
        area = geom.drag.area
        if area is None:
            area = projected_area(geom, mat.T @ (v_rel / speed))
        # F = -1/2 rho Cd A |v| v
        return -0.5 * density * cd * area * speed * v_rel

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> FluidReport:
        """Calcula as forcas para o estado atual (qpos, qvel) e as escreve em
        `data.xfrc_applied`. Chamar antes de cada `mj_step`.

        As linhas de xfrc_applied dos corpos com geom no fluido sao sobrescritas
        (nao somadas ao que havia); as dos outros corpos nao sao tocadas.
        """
        report = FluidReport()
        if not self.geoms:
            return report
        # Posicoes e velocidades do estado atual: depois de um mj_step, xpos ainda
        # e o do inicio do passo, e num MjData novo esta zerado.
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        dt = float(model.opt.timestep)
        up = np.array([0.0, 0.0, 1.0])
        bodies = sorted({g.body_id for g in self.geoms})
        wrench = {b: np.zeros(6) for b in bodies}
        vel = np.zeros(6)

        def add(body: int, force: np.ndarray, point: np.ndarray) -> None:
            wrench[body][:3] += force
            # xfrc_applied age no centro de massa do corpo: forca fora dele leva o torque.
            wrench[body][3:] += np.cross(point - data.xipos[body], force)

        for geom in self.geoms:
            pos = data.geom_xpos[geom.geom_id]
            mat = data.geom_xmat[geom.geom_id].reshape(3, 3)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, geom.geom_id, vel, 0)
            omega, linear = vel[:3].copy(), vel[3:].copy()
            fraction = 0.0
            if self.water is not None:
                w = self.water
                if geom.shape == "sphere":
                    r = geom.size[0]
                    volume, offset = sphere_cap(r, w.level - (pos[2] - r))
                    center = pos - up * offset if volume < geom.volume else pos.copy()
                else:
                    tris = geom.triangles @ mat.T + pos
                    low, high = tris[:, :, 2].min(), tris[:, :, 2].max()
                    if high <= w.level:
                        volume, center = geom.volume, pos.copy()
                    elif low >= w.level:
                        volume, center = 0.0, pos.copy()
                    else:
                        volume, center = submerged_volume(tris, w.level)
                if volume > 0.0:
                    fraction = min(volume / geom.volume, 1.0)
                    # Arquimedes: o empuxo e o peso do fluido deslocado.
                    buoyancy = w.density * self.gravity * volume * up
                    add(geom.body_id, buoyancy, center)
                    report.buoyancy += buoyancy
                    report.submerged_volume += volume
                    v_rel = linear + np.cross(omega, center - pos) - w.velocity
                    drag = fraction * self._quadratic(
                        geom, mat, v_rel, w.density, self._cd(geom, w.cd)
                    )
                    if w.viscosity > 0.0:
                        # Stokes, com o raio da esfera de mesmo volume submerso.
                        r_eq = (3 * volume / (4 * math.pi)) ** (1 / 3)
                        drag = drag - 6 * math.pi * w.viscosity * r_eq * v_rel
                    drag = self._limit(geom, drag, v_rel, dt, report)
                    add(geom.body_id, drag, center)
                    report.drag += drag
            if self.wind is not None and fraction < 1.0:
                a = self.wind
                v_rel = linear - a.velocity
                drag = (1.0 - fraction) * self._quadratic(
                    geom, mat, v_rel, a.density, self._cd(geom, a.cd)
                )
                drag = self._limit(geom, drag, v_rel, dt, report)
                add(geom.body_id, drag, pos)
                report.drag += drag
        for prop in self.propellers:
            force, point, torque, limited = propeller_wrench(prop, model, data, self.water)
            add(prop.body_id, force, point)
            wrench[prop.body_id][3:] += torque
            report.thrust += force
            report.drag_limited |= limited
        for body in bodies:
            data.xfrc_applied[body] = wrench[body]
        return report

    @staticmethod
    def _limit(geom, drag, v_rel, dt, report: FluidReport) -> np.ndarray:
        """Guarda numerica do arrasto explicito: num passo, a forca nao pode mais
        do que zerar a velocidade relativa (|F| dt <= m |v_rel|). `m` e a massa
        da arvore cinematica do corpo."""
        speed = float(np.linalg.norm(v_rel))
        force = float(np.linalg.norm(drag))
        if speed == 0.0 or force == 0.0:
            return drag
        ratio = dt * force / (geom.tree_mass * speed)
        report.stability = max(report.stability, ratio)
        if ratio > 1.0:
            report.drag_limited = True
            return drag / ratio
        return drag
