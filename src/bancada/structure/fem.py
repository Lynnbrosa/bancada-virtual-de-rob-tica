"""Elasticidade linear isotropica 3D em tetraedros, com o scikit-fem.

Escolha: scikit-fem (BSD-3, Python puro sobre numpy e scipy) faz a montagem das
matrizes e a numeracao dos nos de meio de aresta; a fisica (lei constitutiva,
cargas, tensao, energia) fica escrita aqui, linha a linha, e e conferida contra
casos analiticos em tests/test_structure_*.py.

Elemento padrao: tetraedro quadratico de 10 nos (order=2). O tetraedro linear
de 4 nos (order=1) tem deformacao constante por elemento e "trava" em flexao:
fica rigido demais e a flecha sai muito menor que a real em malha grossa
(Cook, Malkus, Plesha e Witt, Concepts and Applications of Finite Element
Analysis, 4a ed., secoes 3.6 e 6.x). O teste de convergencia mostra os dois.

Hipoteses: pequenos deslocamentos, material linear, isotropico e homogeneo,
carga estatica. Nao cobre flambagem, contato, plasticidade nem fadiga.

Ordem das 6 componentes de tensao (Voigt): [xx, yy, zz, xy, yz, zx].
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from bancada.structure.loads import (
    FaceForce,
    FaceTraction,
    FaceWrench,
    LoadCase,
    Selector,
)
from bancada.structure.mesh import TetMesh

# Folga relativa para aceitar que uma face escolhida tem area (evita dividir
# por zero quando a regra geometrica nao pega nenhuma face).
_MIN_AREA = 1e-30


@dataclass(frozen=True)
class ElasticMaterial:
    """Material elastico linear isotropico, em SI.

    Os numeros vem de uma peca `Material` da biblioteca (`from_part`), cujos
    campos sao Quantity com fonte. `part_id` guarda de qual peca vieram.
    """

    youngs_modulus: float  # Pa
    poisson_ratio: float  # adimensional
    density: float | None = None  # kg/m^3, so usada em forca de corpo
    yield_strength: float | None = None  # Pa
    part_id: str | None = None

    def __post_init__(self) -> None:
        if not self.youngs_modulus > 0.0:
            raise ValueError("módulo de elasticidade precisa ser positivo")
        # Estabilidade do material isotropico: -1 < nu < 0.5. Em nu = 0.5 o
        # primeiro parametro de Lame vai a infinito (incompressivel).
        if not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("coeficiente de Poisson precisa estar entre -1 e 0,5 (exclusive)")
        if self.density is not None and not self.density > 0.0:
            raise ValueError("densidade precisa ser positiva")
        if self.yield_strength is not None and not self.yield_strength > 0.0:
            raise ValueError("limite de escoamento precisa ser positivo")

    @classmethod
    def from_part(cls, part, poisson_ratio=None) -> ElasticMaterial:
        """Le uma peca `Material` (bancada.parts.mechanics).

        O coeficiente de Poisson e obrigatorio para a elasticidade 3D. Se a peca
        nao traz, o chamador passa um Quantity com fonte; nao ha valor padrao.
        """
        nu = part.poisson_ratio if part.poisson_ratio is not None else poisson_ratio
        if nu is None:
            raise ValueError(
                f"o material '{part.id}' não tem coeficiente de Poisson; sem ele não há "
                "análise 3D. Preencha poisson_ratio na peça ou passe um Quantity com fonte"
            )
        if not hasattr(nu, "si"):
            raise TypeError("poisson_ratio precisa ser um Quantity com fonte")
        return cls(
            youngs_modulus=part.youngs_modulus.si,
            poisson_ratio=nu.si,
            density=part.density.si,
            yield_strength=None if part.yield_strength is None else part.yield_strength.si,
            part_id=part.id,
        )

    def lame(self) -> tuple[float, float]:
        """Parametros de Lame (lambda, mu) a partir de E e nu.

        lambda = E nu / ((1 + nu)(1 - 2 nu)); mu = G = E / (2 (1 + nu)).
        Timoshenko e Goodier, Theory of Elasticity, 3a ed., cap. 1.
        """
        e, nu = self.youngs_modulus, self.poisson_ratio
        return e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu))


def von_mises(stress: np.ndarray) -> np.ndarray:
    """Tensao equivalente de von Mises a partir de [..., 6] = [xx, yy, zz, xy, yz, zx].

    sigma_vm = sqrt( 1/2 [ (sxx - syy)^2 + (syy - szz)^2 + (szz - sxx)^2 ]
                     + 3 (sxy^2 + syz^2 + szx^2) )

    E a raiz de 3 J2, com J2 o segundo invariante do desviador (criterio da
    energia de distorcao; Shigley, Mechanical Engineering Design, cap. 5). Em
    tracao uniaxial vale exatamente a tensao aplicada.
    """
    s = np.asarray(stress, dtype=float)
    xx, yy, zz, xy, yz, zx = (s[..., i] for i in range(6))
    normal = 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
    shear = 3.0 * (xy**2 + yz**2 + zx**2)
    return np.sqrt(normal + shear)


@dataclass(frozen=True)
class FemResult:
    """Resultado de um caso de carga.

    displacements: (n_nos, 3) m, nos vertices da malha.
    vertex_stress: (n_tets, 4, 6) Pa, tensao nos 4 vertices de cada elemento,
        vista de dentro do elemento (descontinua entre elementos).
    stress: (n_tets, 6) Pa, media no volume de cada elemento.
    von_mises: (n_tets,) Pa, von Mises da tensao media do elemento.
    vertex_von_mises: (n_tets, 4) Pa, von Mises em cada vertice do elemento. O
        maximo de tensao e procurado aqui: no elemento quadratico a tensao varia
        linearmente, entao o extremo esta sempre num vertice.
    strain_energy: J.
    applied_force, reaction_force: resultantes em N. O equilibrio exige
        applied_force + reaction_force = 0.
    applied_moment, reaction_moment: momentos resultantes em N m em relacao a
        origem do sistema de coordenadas; tambem somam zero.
    """

    mesh: TetMesh
    order: int
    n_dofs: int
    displacements: np.ndarray
    vertex_stress: np.ndarray
    stress: np.ndarray
    von_mises: np.ndarray
    vertex_von_mises: np.ndarray
    strain_energy: float
    applied_force: np.ndarray
    reaction_force: np.ndarray
    applied_moment: np.ndarray
    reaction_moment: np.ndarray

    def max_von_mises(self, ignore: Selector | None = None) -> tuple[float, np.ndarray]:
        """Maior von Mises e o ponto onde ocorre (m).

        ignore: regra geometrica opcional; elementos cujo centroide cai nela
        ficam fora da busca (uso: tirar a vizinhanca de uma singularidade
        conhecida, declarando isso no relatorio).
        """
        values = self.vertex_von_mises
        if ignore is not None:
            skip = np.asarray(ignore(self.mesh.centroids().T), dtype=bool)
            if skip.all():
                raise ValueError("a região ignorada cobre a peça inteira")
            values = np.where(skip[:, None], -np.inf, values)
        element, local = np.unravel_index(int(np.argmax(values)), values.shape)
        location = self.mesh.points[self.mesh.tets[element, local]]
        return float(values[element, local]), location.copy()

    def nodal_stress(self) -> np.ndarray:
        """Tensao por no, (n_nos, 6): media dos valores dos elementos vizinhos.

        E um alisamento para leitura e desenho; o veredito usa vertex_stress.
        """
        total = np.zeros((self.mesh.n_nodes, 6))
        count = np.zeros(self.mesh.n_nodes)
        tets = self.mesh.tets
        for local in range(4):
            np.add.at(total, tets[:, local], self.vertex_stress[:, local])
            np.add.at(count, tets[:, local], 1.0)
        return total / count[:, None]


def _facets(skmesh, face: Selector, what: str) -> np.ndarray:
    facets = skmesh.facets_satisfying(face, boundaries_only=True)
    if facets.size == 0:
        raise ValueError(f"a regra geométrica de {what} não pegou nenhuma face do contorno")
    return facets


def solve(mesh: TetMesh, material: ElasticMaterial, case: LoadCase, order: int = 2) -> FemResult:
    """Resolve o equilibrio estatico K u = f para um caso de carga.

    Forma fraca (principio dos trabalhos virtuais): achar u tal que, para todo
    deslocamento virtual v nulo nos apoios,

        int_V sigma(u) : eps(v) dV = int_V rho a . v dV + int_S t . v dS

    com eps = parte simetrica do gradiente e sigma = 2 mu eps + lambda tr(eps) I
    (lei de Hooke isotropica). Hughes, The Finite Element Method, cap. 2.
    """
    from skfem import (
        Basis,
        ElementTetP1,
        ElementTetP2,
        ElementVector,
        FacetBasis,
        Functional,
        LinearForm,
        MeshTet,
        condense,
    )
    from skfem import solve as sk_solve
    from skfem.helpers import dot
    from skfem.models.elasticity import linear_elasticity

    if order not in (1, 2):
        raise ValueError("order precisa ser 1 (tetraedro linear) ou 2 (quadrático)")

    skmesh = MeshTet(mesh.points.T.copy(), mesh.tets.T.copy())
    scalar = ElementTetP2() if order == 2 else ElementTetP1()
    element = ElementVector(scalar)
    basis = Basis(skmesh, element)
    lam, mu = material.lame()
    stiffness = linear_elasticity(lam, mu).assemble(basis)
    load = np.zeros(basis.N)

    # Forca de corpo: densidade vezes aceleracao, por volume.
    if case.acceleration is not None and any(a != 0.0 for a in case.acceleration):
        if material.density is None:
            raise ValueError("força de corpo exige a densidade do material")
        body = material.density * np.asarray(case.acceleration)

        @LinearForm
        def body_form(v, w):
            return body[0] * v[0] + body[1] * v[1] + body[2] * v[2]

        load += body_form.assemble(basis)

    @Functional
    def area_form(w):
        return 1.0 + 0.0 * w.x[0]

    for item in case.loads:
        facets = _facets(skmesh, item.face, "carga")
        face_basis = FacetBasis(skmesh, element, facets=facets)
        area = float(area_form.assemble(face_basis))
        if area <= _MIN_AREA:
            raise ValueError("a face de carga tem área nula")

        if isinstance(item, FaceTraction):
            uniform = np.asarray(item.traction)
            spin = np.zeros(3)
            center = np.zeros(3)
        elif isinstance(item, FaceForce):
            uniform = np.asarray(item.force) / area
            spin = np.zeros(3)
            center = np.zeros(3)
        elif isinstance(item, FaceWrench):
            # Distribuicao linear estaticamente equivalente a (F, M):
            #     t(x) = F / A + b x r,   r = x - c,   c = centroide da face
            # A parcela uniforme tem resultante F e momento nulo em c. A parcela
            # b x r tem resultante nula (int r dA = 0) e momento
            #     int r x (b x r) dA = [ int (|r|^2 I - r r^T) dA ] b = J b
            # (identidade do duplo produto vetorial). Logo b = J^-1 M_c, com
            # M_c = M + (p - c) x F o momento transportado do ponto p para c.
            center = np.array(
                [
                    float(Functional(lambda w, i=i: w.x[i]).assemble(face_basis)) / area
                    for i in range(3)
                ]
            )
            second = np.zeros((3, 3))
            for i in range(3):
                for j in range(i, 3):

                    def moment_form(w, i=i, j=j, center=center):
                        return (w.x[i] - center[i]) * (w.x[j] - center[j])

                    second[i, j] = second[j, i] = float(
                        Functional(moment_form).assemble(face_basis)
                    )
            inertia = np.trace(second) * np.eye(3) - second
            force = np.asarray(item.force)
            moment_c = np.asarray(item.moment) + np.cross(np.asarray(item.point) - center, force)
            uniform = force / area
            spin = np.linalg.solve(inertia, moment_c)
        else:
            raise TypeError(f"carga de tipo desconhecido: {type(item).__name__}")

        def traction_form(v, w, uniform=uniform, spin=spin, center=center):
            r = [w.x[i] - center[i] for i in range(3)]
            t = np.array(
                [
                    uniform[0] + spin[1] * r[2] - spin[2] * r[1],
                    uniform[1] + spin[2] * r[0] - spin[0] * r[2],
                    uniform[2] + spin[0] * r[1] - spin[1] * r[0],
                ]
            )
            return dot(t, v)

        load += LinearForm(traction_form).assemble(face_basis)

    # Apoios: deslocamento nulo, por componente, em todos os graus de liberdade
    # da face (vertices e, no elemento quadratico, meios de aresta).
    names = ("u^1", "u^2", "u^3")
    constrained = []
    for support in case.supports:
        facets = _facets(skmesh, support.face, "apoio")
        keep = [names[i] for i in range(3) if support.fixed[i]]
        constrained.append(basis.get_dofs(facets).all(keep))
    fixed_dofs = np.unique(np.concatenate(constrained))

    node_dofs = basis.nodal_dofs
    if order == 2:
        node_dofs = np.hstack([node_dofs, basis.edge_dofs])
    positions = basis.doflocs[:, node_dofs[0]].T

    # Os apoios precisam impedir os 6 movimentos de corpo rigido (3 translacoes
    # e 3 rotacoes pequenas, u = a + w x r). Cada grau de liberdade preso da uma
    # linha: a componente i de (a + w x r) no ponto. Se o posto dessa matriz for
    # menor que 6, sobra um movimento livre e K e singular.
    component = np.empty(basis.N, dtype=np.int64)
    for i in range(3):
        component[node_dofs[i]] = i
    span = float(np.ptp(mesh.points, axis=0).max())
    r = (basis.doflocs[:, fixed_dofs].T - mesh.points.mean(axis=0)) / span
    comp = component[fixed_dofs]
    rigid = np.zeros((fixed_dofs.size, 6))
    rigid[np.arange(fixed_dofs.size), comp] = 1.0
    for k in range(3):
        axis = np.zeros(3)
        axis[k] = 1.0
        rigid[:, 3 + k] = np.cross(axis, r)[np.arange(fixed_dofs.size), comp]
    if np.linalg.matrix_rank(rigid, tol=1e-8) < 6:
        raise ValueError(
            "os apoios não impedem todos os movimentos de corpo rígido; sem isso não há "
            "solução estática"
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            u = sk_solve(*condense(stiffness, load, D=fixed_dofs))
        except Warning as exc:
            raise ValueError(f"o sistema linear não pôde ser resolvido ({exc})") from exc
    if not np.all(np.isfinite(u)):
        raise ValueError("a solução do sistema linear não é finita")

    # Energia de deformacao U = 1/2 u^T K u (teorema de Clapeyron: igual a
    # metade do trabalho das cargas externas, 1/2 f . u).
    ku = stiffness @ u
    strain_energy = 0.5 * float(u @ ku)

    # Conferencia do sistema linear: nos graus de liberdade livres o residuo
    # K u - f tem de ser zero. Limite 1e-6 da maior forca nodal.
    residual = ku - load
    free = np.ones(basis.N, dtype=bool)
    free[fixed_dofs] = False
    scale = float(np.abs(load).max())
    if scale > 0.0 and float(np.abs(residual[free]).max()) > 1e-6 * scale:
        raise ValueError("o sistema linear foi resolvido com resíduo alto; resultado descartado")

    # Resultantes. As funcoes de forma nodais somam 1 e reproduzem x em cada
    # ponto (soma N_i = 1, soma N_i x_i = x), entao a soma das forcas nodais e a
    # forca total e a soma de x_i x f_i e o momento total em relacao a origem.
    applied_nodal = load[node_dofs].T
    reaction_nodal = residual[node_dofs].T
    applied = applied_nodal.sum(axis=0)
    reaction = reaction_nodal.sum(axis=0)
    applied_moment = np.cross(positions, applied_nodal).sum(axis=0)
    reaction_moment = np.cross(positions, reaction_nodal).sum(axis=0)

    # Tensao nos 4 vertices de cada elemento: gradiente de u avaliado nos
    # vertices do tetraedro de referencia, na ordem local da malha.
    reference_vertices = np.array(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    vertex_basis = Basis(skmesh, element, quadrature=(reference_vertices, np.full(4, 1.0 / 24.0)))
    grad = np.asarray(vertex_basis.interpolate(u).grad)  # (3, 3, n_tets, 4): du_i/dx_j
    strain = 0.5 * (grad + grad.transpose(1, 0, 2, 3))
    trace = strain[0, 0] + strain[1, 1] + strain[2, 2]
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))
    vertex_stress = np.empty((mesh.n_tets, 4, 6))
    for column, (i, j) in enumerate(pairs):
        value = 2.0 * mu * strain[i, j]
        if i == j:
            value = value + lam * trace
        vertex_stress[:, :, column] = value
    # A tensao e linear (order=2) ou constante (order=1) no elemento; a media
    # no volume de uma funcao linear num tetraedro e a media dos 4 vertices.
    stress = vertex_stress.mean(axis=1)

    return FemResult(
        mesh=mesh,
        order=order,
        n_dofs=int(basis.N),
        displacements=np.column_stack([u[basis.nodal_dofs[i]] for i in range(3)]),
        vertex_stress=vertex_stress,
        stress=stress,
        von_mises=von_mises(stress),
        vertex_von_mises=von_mises(vertex_stress),
        strain_energy=strain_energy,
        applied_force=applied,
        reaction_force=reaction,
        applied_moment=applied_moment,
        reaction_moment=reaction_moment,
    )
