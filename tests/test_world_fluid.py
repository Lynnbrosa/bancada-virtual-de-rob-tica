"""Fase 7, fluidos: empuxo contra Arquimedes, velocidade terminal contra o
arrasto analitico, vento, e a geometria do volume submerso.

Cada tolerancia abaixo e a publicada no relatorio da fase.
"""

import math

import mujoco
import numpy as np
import pytest

from bancada.physics.fluid import (
    DEFAULT_DRAG_COEFFICIENT,
    DragSpec,
    FluidError,
    FluidGeom,
    FluidModel,
    _box_triangles,
    _cylinder_triangles,
    projected_area,
    sphere_cap,
    submerged_volume,
)
from bancada.scenario.schema import Scenario
from bancada.scenario.worlds import standalone_mjcf, world_mjcf

G = 9.80665
RHO = 1000.0


def q(value, unit="dimensionless"):
    return {
        "value": value,
        "unit": unit,
        "source": {"note": "valor escolhido para o teste"},
        "confidence": "estimado",
    }


def water(level="20 m", density=RHO, gravity=None, **extra) -> Scenario:
    data = {
        "name": "tanque",
        "world": {
            "type": "water",
            "friction": q(0.5),
            "level": level,
            "density": q(density, "kg/m^3"),
            **extra,
        },
    }
    if gravity is not None:
        data["gravity"] = gravity
    return Scenario.model_validate(data)


def wind(velocity, density=1.2, gravity="9.80665 m/s^2") -> Scenario:
    return Scenario.model_validate(
        {
            "name": "vento",
            "gravity": gravity,
            "world": {
                "type": "wind",
                "friction": q(0.5),
                "velocity": velocity,
                "air_density": q(density, "kg/m^3"),
            },
        }
    )


def free_body(name, geom, pos, quat="1 0 0 0") -> str:
    return (
        f'<body name="{name}" pos="{pos}" quat="{quat}"><freejoint/>'
        f'<geom name="{name}" {geom}/></body>'
    )


def build(scenario, bodies, timestep=0.001, overrides=None):
    xml = standalone_mjcf(
        world_mjcf(scenario.world),
        extra_bodies=bodies,
        timestep=timestep,
        gravity=scenario.gravity,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return model, data, FluidModel.from_scenario(scenario, model, overrides=overrides)


def advance(model, data, fluid, seconds):
    for _ in range(round(seconds / model.opt.timestep)):
        fluid.apply(model, data)
        mujoco.mj_step(model, data)


# --- por que nao o fluido nativo ---


def test_native_mujoco_fluid_has_no_buoyancy():
    # Esfera parada com a densidade do meio: Arquimedes da aceleracao zero. O
    # modelo nativo (option density) da -g. E o motivo de physics/fluid.py existir.
    xml = (
        '<mujoco><option density="1000" gravity="0 0 -9.80665"/><worldbody>'
        '<body><freejoint/><geom type="sphere" size="0.05" density="1000"/></body>'
        "</worldbody></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.qacc[2] == pytest.approx(-G)


# --- geometria do volume submerso ---


def test_sphere_cap_volume_and_centroid():
    r = 0.3
    assert sphere_cap(r, 0.0)[0] == 0.0
    assert sphere_cap(r, 2 * r)[0] == pytest.approx(4 / 3 * math.pi * r**3)
    assert sphere_cap(r, 5 * r)[0] == pytest.approx(4 / 3 * math.pi * r**3)
    volume, offset = sphere_cap(r, r)
    assert volume == pytest.approx(2 / 3 * math.pi * r**3)
    # Centroide do hemisferio: 3 r / 8 do centro.
    assert offset == pytest.approx(3 * r / 8)
    # Calota qualquer contra a integral numerica de pi (r^2 - z^2) dz.
    h = 0.11
    z = np.linspace(-r, -r + h, 200001)
    area = math.pi * (r**2 - z**2)
    numeric = float(((area[1:] + area[:-1]) / 2 * np.diff(z)).sum())
    moment = float(((area * z)[1:] + (area * z)[:-1]).sum() / 2 * (z[1] - z[0]))
    volume, offset = sphere_cap(r, h)
    assert volume == pytest.approx(numeric, rel=1e-8)
    assert offset == pytest.approx(-moment / numeric, rel=1e-8)


def test_box_cut_by_the_water_plane_is_exact():
    tris = _box_triangles((0.4, 0.2, 0.1))
    # De pe, com 30 mm abaixo da agua: area da base vezes o calado.
    volume, center = submerged_volume(tris, level=-0.05 + 0.03)
    assert volume == pytest.approx(0.4 * 0.2 * 0.03, rel=1e-12)
    assert center == pytest.approx([0, 0, -0.05 + 0.015], abs=1e-12)
    # Girada 30 graus em y e com o centro na linha d'agua: metade do volume, e o
    # centroide da metade de baixo simetrico ao da metade de cima.
    a = math.radians(30)
    rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    turned = tris @ rot.T
    volume, center = submerged_volume(turned, level=0.0)
    assert volume == pytest.approx(0.4 * 0.2 * 0.1 / 2, rel=1e-12)
    flipped = turned.copy()
    flipped[:, :, 2] *= -1
    upper, upper_center = submerged_volume(flipped[:, ::-1], level=0.0)
    assert upper == pytest.approx(volume, rel=1e-12)
    assert center == pytest.approx([-upper_center[0], 0, upper_center[2]], abs=1e-12)
    # Toda submersa e toda fora.
    assert submerged_volume(turned, 1.0)[0] == pytest.approx(0.008, rel=1e-12)
    assert submerged_volume(turned, -1.0)[0] == 0.0


def test_cylinder_prism_error_is_within_published_bound():
    r, length = 0.05, 0.2
    total = math.pi * r * r * length
    tris = _cylinder_triangles(r, length)
    # Em pe (eixo vertical): exato para qualquer calado.
    volume, _ = submerged_volume(tris, level=-length / 2 + 0.07)
    assert volume == pytest.approx(math.pi * r * r * 0.07, rel=1e-12)
    # Deitado (eixo em x): area do segmento circular vezes o comprimento,
    # A = r^2 acos((r - h) / r) - (r - h) sqrt(2 r h - h^2).
    lying = tris[:, :, [2, 1, 0]][:, ::-1]
    worst = 0.0
    for h in np.linspace(0.0, 2 * r, 81)[1:-1]:
        exact = (r * r * math.acos((r - h) / r) - (r - h) * math.sqrt(2 * r * h - h * h)) * length
        volume, _ = submerged_volume(lying, level=-r + h)
        worst = max(worst, abs(volume - exact) / total)
    # Publicado em physics/fluid.py: abaixo de 0,005% do volume total com 48 lados.
    assert worst < 5e-5


def test_projected_area_formulas():
    def geom(shape, size, tris=None):
        return FluidGeom(0, 1, shape, size, 1.0, tris, DragSpec(), 1.0)

    diag = np.ones(3) / math.sqrt(3)
    # Cubo de lado a visto pela diagonal: hexagono de area sqrt(3) a^2.
    assert projected_area(geom("box", (0.2, 0.2, 0.2)), diag) == pytest.approx(math.sqrt(3) * 0.04)
    assert projected_area(geom("box", (0.2, 0.3, 0.5)), np.array([0, 0, 1.0])) == pytest.approx(
        0.06
    )
    cyl = geom("cylinder", (0.05, 0.3))
    assert projected_area(cyl, np.array([0, 0, 1.0])) == pytest.approx(math.pi * 0.05**2)
    assert projected_area(cyl, np.array([1.0, 0, 0])) == pytest.approx(2 * 0.05 * 0.3)
    # Malha convexa (a caixa em triangulos) da o mesmo que a formula da caixa.
    mesh = geom("mesh", (), _box_triangles((0.2, 0.3, 0.5)))
    assert projected_area(mesh, diag) == pytest.approx(
        projected_area(geom("box", (0.2, 0.3, 0.5)), diag)
    )


# --- empuxo contra Arquimedes ---


def test_neutral_sphere_fully_submerged_stays_in_equilibrium():
    r = 0.05
    mass = RHO * 4 / 3 * math.pi * r**3
    scenario = water()
    model, data, fluid = build(
        scenario, [free_body("esfera", f'type="sphere" size="{r}" mass="{mass!r}"', "0 0 10")]
    )
    report = fluid.apply(model, data)
    # F = rho g V, igual ao peso.
    assert report.buoyancy[2] == pytest.approx(mass * G, rel=1e-12)
    advance(model, data, fluid, 5.0)
    assert abs(data.qpos[2] - 10.0) < 1e-9
    assert abs(data.qvel[2]) < 1e-9


def test_buoyancy_force_on_partially_submerged_primitives():
    # Forca de empuxo de cada primitiva parada, contra rho g V_submerso.
    scenario = water(level="1 m")
    bodies = [
        free_body("esfera", 'type="sphere" size="0.1" mass="1"', "0 0 1.04"),
        free_body("caixa", 'type="box" size="0.2 0.1 0.05" mass="1"', "1 0 1.02"),
        free_body("cilindro", 'type="cylinder" size="0.1 0.15" mass="1"', "2 0 0.9"),
    ]
    model, data, fluid = build(scenario, bodies)
    fluid.apply(model, data)
    h = 0.06  # calota da esfera: nivel 1, fundo em 0,94
    expected = {
        "esfera": math.pi * h * h * (3 * 0.1 - h) / 3,
        "caixa": 0.4 * 0.2 * 0.03,
        "cilindro": math.pi * 0.01 * 0.25,
    }
    for name, volume in expected.items():
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        assert data.xfrc_applied[body][2] == pytest.approx(RHO * G * volume, rel=1e-9)
        # Corpo de pe: empuxo passa pelo centro de massa, sem torque.
        assert data.xfrc_applied[body][3:] == pytest.approx([0, 0, 0], abs=1e-9)


@pytest.mark.parametrize("ratio", [0.25, 0.5, 0.8])
def test_floating_sphere_stops_at_the_archimedes_waterline(ratio):
    # Esfera com densidade ratio * rho flutua com a calota de volume ratio * V
    # abaixo da agua: h^2 (3 r - h) = 4 r^3 ratio (resolvida por bissecao).
    r = 0.05
    mass = ratio * RHO * 4 / 3 * math.pi * r**3
    lo, hi = 0.0, 2 * r
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mid * mid * (3 * r - mid) < 4 * r**3 * ratio else (lo, mid)
    z_eq = 1.0 + r - lo
    # Viscosidade alta so para amortecer a oscilacao; a linha d'agua nao depende dela.
    scenario = water(level="1 m", viscosity=q(20.0, "Pa*s"))
    model, data, fluid = build(
        scenario, [free_body("boia", f'type="sphere" size="{r}" mass="{mass!r}"', "0 0 1.03")]
    )
    advance(model, data, fluid, 6.0)
    # Tolerancia publicada: 0,01 mm (0,02% do raio).
    assert data.qpos[2] == pytest.approx(z_eq, abs=1e-5)
    assert abs(data.qvel[2]) < 1e-5


def test_floating_box_and_upright_cylinder_draft():
    # Calado d = m / (rho * area da base) (Arquimedes para corpo de paredes retas).
    scenario = water(level="1 m", viscosity=q(30.0, "Pa*s"))
    box_mass, cyl_mass = 3.0, 2.0
    bodies = [
        free_body("caixa", f'type="box" size="0.2 0.15 0.05" mass="{box_mass}"', "0 0 1.02"),
        free_body("cilindro", f'type="cylinder" size="0.15 0.04" mass="{cyl_mass}"', "2 0 1.0"),
    ]
    model, data, fluid = build(scenario, bodies)
    advance(model, data, fluid, 8.0)
    box_draft = box_mass / (RHO * 0.4 * 0.3)
    cyl_draft = cyl_mass / (RHO * math.pi * 0.15**2)
    # Tolerancia publicada: 0,01 mm.
    assert data.body("caixa").xpos[2] == pytest.approx(1.0 - box_draft + 0.05, abs=1e-5)
    assert data.body("cilindro").xpos[2] == pytest.approx(1.0 - cyl_draft + 0.04, abs=1e-5)
    # Continuam de pe (formas largas sao estaveis).
    assert data.body("caixa").xmat[8] == pytest.approx(1.0, abs=1e-9)
    assert data.body("cilindro").xmat[8] == pytest.approx(1.0, abs=1e-9)


def test_floating_body_released_at_the_waterline_without_drag_stays():
    box_mass = 3.0
    draft = box_mass / (RHO * 0.4 * 0.3)
    scenario = water(level="1 m")
    model, data, fluid = build(
        scenario,
        [
            free_body(
                "caixa",
                f'type="box" size="0.2 0.15 0.05" mass="{box_mass}"',
                f"0 0 {1.0 - draft + 0.05!r}",
            )
        ],
    )
    advance(model, data, fluid, 3.0)
    assert data.qpos[2] == pytest.approx(1.0 - draft + 0.05, abs=1e-9)


def test_righting_moment_matches_the_metacentric_formula():
    # Caixa L x B x H flutuando com calado d, inclinada de um angulo pequeno phi
    # em torno de x. Momento restaurador (estabilidade inicial de navios,
    # Rawson e Tupper, "Basic Ship Theory", cap. 4):
    #   M = rho g V_sub * GM * sen(phi), GM = KB + BM - KG,
    #   KB = d / 2, BM = I / V_sub = B^2 / (12 d), KG = H / 2.
    length, beam, height, draft = 0.6, 0.4, 0.2, 0.08
    phi = math.radians(1.0)
    scenario = water(level="1 m")
    z = 1.0 - draft + height / 2
    quat = f"{math.cos(phi / 2)!r} {math.sin(phi / 2)!r} 0 0"
    model, data, fluid = build(
        scenario,
        [
            free_body(
                "casco",
                f'type="box" size="{length / 2} {beam / 2} {height / 2}" mass="1"',
                f"0 0 {z!r}",
                quat,
            )
        ],
    )
    fluid.apply(model, data)
    volume = length * beam * draft
    gm = draft / 2 + beam**2 / (12 * draft) - height / 2
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "casco")
    force, torque = data.xfrc_applied[body][:3], data.xfrc_applied[body][3:]
    # O volume deslocado nao muda em primeira ordem ao girar em torno do centro.
    assert force[2] == pytest.approx(RHO * G * volume, rel=1e-3)
    # Momento restaurador: sinal contrario ao giro. Tolerancia de 0,5% (termos
    # de segunda ordem em phi).
    assert torque[0] == pytest.approx(-RHO * G * volume * gm * math.sin(phi), rel=5e-3)


# --- arrasto ---


def test_falling_sphere_reaches_analytic_terminal_velocity():
    # Esfera de aco caindo na agua. Com empuxo, g_ef = g (1 - rho / rho_esfera);
    # do equilibrio m g_ef = 1/2 rho Cd A v^2:
    #   v_t = sqrt(2 m g_ef / (rho Cd A)),
    # e a queda a partir do repouso segue v(t) = v_t tanh(g_ef t / v_t).
    r, rho_s = 0.02, 7850.0
    mass = rho_s * 4 / 3 * math.pi * r**3
    cd, area = DEFAULT_DRAG_COEFFICIENT["sphere"], math.pi * r * r
    g_ef = G * (1 - RHO / rho_s)
    v_t = math.sqrt(2 * mass * g_ef / (RHO * cd * area))
    scenario = water(level="30 m")
    model, data, fluid = build(
        scenario, [free_body("esfera", f'type="sphere" size="{r}" mass="{mass!r}"', "0 0 25")]
    )
    for t in (0.1, 0.3, 1.0):
        advance(model, data, fluid, t - data.time)
        # Tolerancia publicada no transitorio: 0,5% de v_t.
        assert -data.qvel[2] == pytest.approx(v_t * math.tanh(g_ef * t / v_t), abs=5e-3 * v_t)
    advance(model, data, fluid, 4.0 - data.time)
    # Tolerancia publicada no regime: 0,01%.
    assert -data.qvel[2] == pytest.approx(v_t, rel=1e-4)
    assert not fluid.apply(model, data).drag_limited


def test_stokes_terminal_velocity_with_linear_drag_only():
    # So arrasto linear (Cd = 0): v_t = m g_ef / (6 pi mu r) (Stokes).
    r, rho_s, mu = 0.01, 2000.0, 5.0
    mass = rho_s * 4 / 3 * math.pi * r**3
    v_t = mass * G * (1 - RHO / rho_s) / (6 * math.pi * mu * r)
    scenario = water(level="30 m", viscosity=q(mu, "Pa*s"))
    model, data, fluid = build(
        scenario,
        [free_body("esfera", f'type="sphere" size="{r}" mass="{mass!r}"', "0 0 25")],
        overrides={"esfera": DragSpec(cd=0.0)},
    )
    advance(model, data, fluid, 1.0)
    assert -data.qvel[2] == pytest.approx(v_t, rel=1e-4)


def test_stokes_force_is_the_quadratic_law_with_cd_24_over_reynolds():
    # Outra forma da mesma lei (Morrison, 2013, p. 1): Cd = 24 / Re, com
    # Re = rho v (2 r) / mu e area pi r^2. Confere o 6 pi sem repeti-lo.
    r, mu, speed = 0.01, 5.0, 0.02
    scenario = water(level="30 m", viscosity=q(mu, "Pa*s"))
    model, data, fluid = build(
        scenario,
        [free_body("esfera", f'type="sphere" size="{r}" mass="1"', "0 0 10")],
        overrides={"esfera": DragSpec(cd=0.0)},
    )
    data.qvel[0] = speed
    reynolds = RHO * speed * 2 * r / mu
    assert reynolds < 0.1
    expected = 0.5 * RHO * speed**2 * math.pi * r**2 * 24 / reynolds
    assert fluid.apply(model, data).drag[0] == pytest.approx(-expected, rel=1e-9)


def test_default_sphere_drag_against_an_independent_correlation():
    # Morrison, "Data Correlation for Drag Coefficient for Sphere", 2013, eq. 1,
    # ajustada aos dados de Schlichting (1955):
    # galileoandeinstein.phys.virginia.edu/more_stuff/Applets/Projectile/
    # DataCorrelationForSphereDrag2013.pdf
    def morrison(re):
        a, b = re / 5.0, re / 263_000
        return (
            24 / re
            + 2.6 * a / (1 + a**1.52)
            + 0.411 * b**-7.94 / (1 + b**-8.00)
            + re**0.80 / 461_000
        )

    ratio = [DEFAULT_DRAG_COEFFICIENT["sphere"] / morrison(re) for re in (1e4, 3e4, 1e5)]
    # Publicado em physics/fluid.py: o padrao fica de 10% a 20% acima.
    assert all(1.08 < x < 1.21 for x in ratio)
    # Depois da crise do arrasto o padrao nao vale: mais que o dobro do real.
    assert DEFAULT_DRAG_COEFFICIENT["sphere"] / morrison(5e5) > 2


def test_body_drag_override_and_scenario_coefficient():
    # Cd do corpo (DragSpec) manda sobre o do cenario, que manda sobre a tabela.
    r = 0.05
    scenario = water(drag_coefficients={"sphere": q(0.8)})
    bodies = [
        free_body("a", f'type="sphere" size="{r}" mass="1"', "0 0 10"),
        free_body("b", f'type="sphere" size="{r}" mass="1"', "1 0 10"),
    ]
    model, data, fluid = build(scenario, bodies, overrides={"b": DragSpec(cd=0.2, area=0.01)})
    data.qvel[0] = data.qvel[6] = 1.0
    fluid.apply(model, data)
    weight_minus = RHO * G * 4 / 3 * math.pi * r**3
    a, b = data.body("a").id, data.body("b").id
    assert data.xfrc_applied[a][0] == pytest.approx(-0.5 * RHO * 0.8 * math.pi * r * r)
    assert data.xfrc_applied[b][0] == pytest.approx(-0.5 * RHO * 0.2 * 0.01)
    assert data.xfrc_applied[a][2] == pytest.approx(weight_minus)


def test_wind_pushes_a_free_body_towards_the_wind_speed():
    # Sem gravidade nem chao por perto. m dv/dt = 1/2 rho Cd A (U - v)^2 a partir
    # do repouso tem solucao v(t) = U - U / (1 + k U t), k = rho Cd A / (2 m): a
    # velocidade tende a do vento (de forma algebrica, nao exponencial).
    r, mass, speed = 0.1, 0.05, 8.0
    direction = np.array([0.6, 0.8, 0.0])
    velocity = [f"{c * speed} m/s" for c in direction]
    scenario = wind(velocity, gravity="0 m/s^2")
    model, data, fluid = build(
        scenario, [free_body("bola", f'type="sphere" size="{r}" mass="{mass}"', "0 0 50")]
    )
    k = 1.2 * DEFAULT_DRAG_COEFFICIENT["sphere"] * math.pi * r * r / (2 * mass)
    for t in (0.5, 2.0, 10.0, 60.0):
        advance(model, data, fluid, t - data.time)
        expected = speed - speed / (1 + k * speed * t)
        # Tolerancia publicada: 0,1% da velocidade do vento.
        assert data.qvel[:3] @ direction == pytest.approx(expected, abs=1e-3 * speed)
        assert np.linalg.norm(np.cross(data.qvel[:3], direction)) < 1e-9
    # Em 60 s ja passou de 98% da velocidade do vento, sem ultrapassar.
    assert 0.98 * speed < data.qvel[:3] @ direction < speed


def test_wind_alone_adds_no_buoyancy():
    scenario = wind(["3 m/s", "0 m/s", "0 m/s"])
    model, data, fluid = build(
        scenario, [free_body("bola", 'type="sphere" size="0.1" mass="1"', "0 0 5")]
    )
    report = fluid.apply(model, data)
    assert report.buoyancy == pytest.approx([0, 0, 0])
    assert data.xfrc_applied[1][2] == 0.0
    assert data.xfrc_applied[1][0] > 0.0


def test_water_current_drags_the_body_along():
    r = 0.05
    mass = RHO * 4 / 3 * math.pi * r**3
    scenario = water(current=["0.5 m/s", "0 m/s", "0 m/s"])
    model, data, fluid = build(
        scenario, [free_body("esfera", f'type="sphere" size="{r}" mass="{mass!r}"', "0 0 10")]
    )
    k = RHO * DEFAULT_DRAG_COEFFICIENT["sphere"] * math.pi * r * r / (2 * mass)
    advance(model, data, fluid, 5.0)
    assert data.qvel[0] == pytest.approx(0.5 - 0.5 / (1 + k * 0.5 * 5.0), abs=5e-4)


# --- quem entra, quem fica fora, e guardas ---


def test_static_and_massless_marker_geoms_are_ignored():
    scenario = water(level="5 m")
    body = (
        '<body name="chassi" pos="0 0 2"><freejoint/>'
        '<geom name="chassi" type="box" size="0.1 0.1 0.1" mass="1"/>'
        '<geom name="mount_bat" type="sphere" size="0.005" mass="0.2" contype="0" '
        'conaffinity="0"/></body>'
    )
    model, data, fluid = build(scenario, [body])
    assert [g.shape for g in fluid.geoms] == ["box"]
    report = fluid.apply(model, data)
    assert report.submerged_volume == pytest.approx(0.008)
    assert data.xfrc_applied[0] == pytest.approx(np.zeros(6))


def test_scenario_without_fluid_gives_an_inactive_model():
    scenario = Scenario.model_validate(
        {"name": "seco", "world": {"type": "plane", "friction": q(0.7)}}
    )
    xml = standalone_mjcf(
        world_mjcf(scenario.world),
        extra_bodies=[free_body("c", 'type="capsule" size="0.1 0.2" mass="1"', "0 0 1")],
    )
    model = mujoco.MjModel.from_xml_string(xml)
    fluid = FluidModel.from_scenario(scenario, model)
    assert not fluid.active and fluid.geoms == []
    data = mujoco.MjData(model)
    fluid.apply(model, data)
    assert not data.xfrc_applied.any()


def test_unsupported_shape_is_refused_not_silently_dry():
    with pytest.raises(FluidError, match="forma de geom"):
        build(water(), [free_body("c", 'type="capsule" size="0.1 0.2" mass="1"', "0 0 1")])


def _mesh_world(scenario, vertices, cd=None):
    wx = world_mjcf(scenario.world)
    wx.assets.append(f'<mesh name="casco" vertex="{vertices}"/>')
    xml = standalone_mjcf(
        wx, extra_bodies=[free_body("casco", 'type="mesh" mesh="casco" mass="1"', "0 0 1.0")]
    )
    model = mujoco.MjModel.from_xml_string(xml)
    overrides = {"casco": DragSpec(cd=cd)} if cd is not None else None
    return (
        model,
        mujoco.MjData(model),
        FluidModel.from_scenario(scenario, model, overrides=overrides),
    )


def test_closed_mesh_buoyancy_matches_the_box_it_represents():
    # Malha de 8 vertices (o MuJoCo gera o casco convexo): uma caixa 0,4 x 0,2 x 0,1.
    verts = " ".join(
        f"{sx * 0.2} {sy * 0.1} {sz * 0.05}" for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    )
    scenario = water(level="1.02 m")
    with pytest.raises(FluidError, match="coeficiente de arrasto"):
        _mesh_world(scenario, verts)
    model, data, fluid = _mesh_world(scenario, verts, cd=1.0)
    assert fluid.geoms[0].volume == pytest.approx(0.008, rel=1e-6)
    report = fluid.apply(model, data)
    # Centro em z = 1,0 e nivel em 1,02: 70 mm dos 100 mm submersos.
    assert report.buoyancy[2] == pytest.approx(RHO * G * 0.4 * 0.2 * 0.07, rel=1e-6)


def test_apply_overwrites_instead_of_accumulating_and_keeps_no_state():
    scenario = water(level="1 m")
    model, data, fluid = build(
        scenario, [free_body("caixa", 'type="box" size="0.2 0.1 0.05" mass="1"', "0 0 1.02")]
    )
    fluid.apply(model, data)
    first = data.xfrc_applied.copy()
    fluid.apply(model, data)
    assert np.array_equal(first, data.xfrc_applied)
    # Um MjData novo no mesmo estado recebe exatamente a mesma forca.
    other = mujoco.MjData(model)
    fluid.apply(model, other)
    assert np.array_equal(first, other.xfrc_applied)


def test_explicit_drag_is_limited_and_reported_when_the_step_is_too_long():
    # Corpo leve e rapido em fluido denso com passo longo: sem a guarda a forca
    # inverteria a velocidade num passo e a simulacao explodiria.
    scenario = water(gravity="0 m/s^2")
    model, data, fluid = build(
        scenario,
        [free_body("folha", 'type="box" size="0.5 0.5 0.001" mass="0.001"', "0 0 10")],
        timestep=0.01,
    )
    data.qvel[2] = -5.0
    report = fluid.apply(model, data)
    assert report.drag_limited and report.stability > 1.0
    for _ in range(50):
        fluid.apply(model, data)
        mujoco.mj_step(model, data)
    assert -5.0 <= data.qvel[2] <= 1e-9


def test_loose_object_from_the_scenario_floats_at_its_waterline():
    # Objeto solto declarado no cenario: flutua no calado de Arquimedes e usa o
    # Cd proprio.
    scenario = water(
        level="0.5 m",
        viscosity=q(30.0, "Pa*s"),
        objects=[
            {
                "name": "boia",
                "geometry": {"shape": "box", "size": ["300 mm", "300 mm", "100 mm"]},
                "mass": q(4.5, "kg"),
                "pose": {"xyz": ["1 m", "0 m", "0.5 m"]},
                "drag_coefficient": q(0.9),
            }
        ],
    )
    model, data, fluid = build(scenario, [])
    assert fluid.geoms[0].drag.cd == pytest.approx(0.9)
    advance(model, data, fluid, 6.0)
    draft = 4.5 / (RHO * 0.09)
    assert data.body("objeto_boia").xpos[2] == pytest.approx(0.5 - draft + 0.05, abs=1e-5)


def test_geom_names_select_the_volume_geoms_of_a_compiled_robot():
    # Corpo com o geom de volume sem colisao e cascos de colisao que repetem o
    # volume (como uma peca da oficina compilada): so o geom nomeado entra.
    scenario = water(level="5 m")
    body = (
        '<body name="peca" pos="0 0 2"><freejoint/>'
        '<geom name="peca" type="box" size="0.1 0.1 0.1" mass="1" contype="0" conaffinity="0"/>'
        '<geom name="peca_c0" type="box" size="0.1 0.1 0.1" mass="0"/>'
        '<geom name="mount_bat" type="sphere" size="0.005" mass="0.2" contype="0" '
        'conaffinity="0"/></body>'
    )
    xml = standalone_mjcf(world_mjcf(scenario.world), extra_bodies=[body])
    model = mujoco.MjModel.from_xml_string(xml)
    fluid = FluidModel.from_scenario(scenario, model, geom_names=["peca"])
    assert [g.geom_id for g in fluid.geoms] == [model.geom("peca").id]
    report = fluid.apply(model, mujoco.MjData(model))
    assert report.submerged_volume == pytest.approx(0.008)
    with pytest.raises(FluidError, match="não existem"):
        FluidModel.from_scenario(scenario, model, geom_names=["sumiu"])
    with pytest.raises(FluidError, match="corpo fixo"):
        FluidModel.from_scenario(scenario, model, geom_names=["ground"])


def test_drag_overrides_reads_optional_body_fields_with_source():
    from types import SimpleNamespace

    from bancada.core.quantity import Quantity
    from bancada.physics.fluid import drag_overrides

    cd = Quantity.model_validate(q(0.9))
    area = Quantity.model_validate(q(120, "cm^2"))
    robot = SimpleNamespace(
        bodies=[
            SimpleNamespace(name="chassi", drag_coefficient=cd, reference_area=area),
            SimpleNamespace(name="roda", drag_coefficient=None, reference_area=None),
            SimpleNamespace(name="antigo"),  # corpo de schema sem os campos
        ]
    )
    found = drag_overrides(robot)
    assert set(found) == {"chassi"}
    assert found["chassi"].cd == pytest.approx(0.9)
    assert found["chassi"].area == pytest.approx(0.012)
