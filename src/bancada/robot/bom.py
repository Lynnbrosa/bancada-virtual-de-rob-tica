"""Lista de materiais: o que o robo usa, quanto pesa e quanto custa."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from bancada.parts.schema import Offer, PartBase
from bancada.robot.schema import Robot


@dataclass(frozen=True)
class BomLine:
    part_id: str
    model: str
    quantity: int
    unit_mass: float | None  # kg
    offer: Offer | None  # a oferta mais barata conhecida


@dataclass(frozen=True)
class Bom:
    lines: list[BomLine]
    structure_mass: float  # kg: corpos do robo (chassi, rodas), que nao sao pecas
    parts_mass: float  # kg
    cost_by_currency: dict[str, float]
    unpriced: list[str]  # ids de pecas sem preco

    @property
    def total_mass(self) -> float:
        return self.structure_mass + self.parts_mass


def bill_of_materials(robot: Robot, library: dict[str, PartBase]) -> Bom:
    counts = Counter(m.part for m in robot.mounts)
    lines, cost, unpriced = [], Counter(), []
    parts_mass = 0.0
    for part_id, quantity in sorted(counts.items()):
        part = library[part_id]
        offer = min(part.offers, key=lambda o: o.price) if part.offers else None
        if offer is None:
            unpriced.append(part_id)
        else:
            cost[offer.currency] += offer.price * quantity
        mass = part.mass.si if part.mass else None
        parts_mass += (mass or 0.0) * quantity
        lines.append(BomLine(part_id, part.model, quantity, mass, offer))
    structure = sum(b.mass or 0.0 for b in robot.bodies)
    structure += sum(t.belt_mass for t in robot.tracks)
    return Bom(lines, structure, parts_mass, dict(cost), unpriced)
