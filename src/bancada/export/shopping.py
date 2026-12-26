"""Lista de compras a partir da lista de materiais (robot/bom.py).

Agrupada por fornecedor, com link e preco quando a peca tem oferta. Para cada
peca vale a oferta mais barata conhecida (a mesma escolha de bill_of_materials).
Totais por moeda: moedas NAO sao convertidas, porque a bancada nao tem cotacao
com fonte. Pecas sem oferta saem numa lista a parte, sem preco inventado.

Os corpos da estrutura (chassi, rodas de cota de projeto) nao sao pecas da
biblioteca e nao tem oferta: aparecem como itens a fabricar ou a escolher.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date

from bancada.parts.schema import PartBase
from bancada.robot.bom import bill_of_materials
from bancada.robot.schema import Box, Cylinder, Mesh, Robot, Sphere
from bancada.robot.tracks import describe_belt


@dataclass(frozen=True)
class ShoppingLine:
    part_id: str
    manufacturer: str
    model: str
    quantity: int
    supplier: str
    unit_price: float
    currency: str
    url: str | None
    checked_on: date

    @property
    def subtotal(self) -> float:
        return self.unit_price * self.quantity


@dataclass(frozen=True)
class UnpricedLine:
    part_id: str
    manufacturer: str
    model: str
    quantity: int
    datasheet_url: str | None


@dataclass(frozen=True)
class ShoppingList:
    robot: str
    by_supplier: dict[str, list[ShoppingLine]]  # fornecedores em ordem alfabetica
    totals: dict[str, float]  # moeda -> total
    unpriced: list[UnpricedLine]
    structure: list[tuple[str, str]]  # (corpo, descricao da geometria)

    @property
    def lines(self) -> list[ShoppingLine]:
        return [line for lines in self.by_supplier.values() for line in lines]

    def supplier_totals(self, supplier: str) -> dict[str, float]:
        totals: dict[str, float] = {}
        for line in self.by_supplier[supplier]:
            totals[line.currency] = totals.get(line.currency, 0.0) + line.subtotal
        return totals


def _mm(value: float) -> str:
    return f"{value * 1000:g} mm"


def describe_geometry(geometry) -> str:
    if isinstance(geometry, Box):
        return "caixa de " + " x ".join(_mm(v) for v in geometry.size)
    if isinstance(geometry, Cylinder):
        return f"cilindro de raio {_mm(geometry.radius)} e comprimento {_mm(geometry.length)}"
    if isinstance(geometry, Sphere):
        return f"esfera de raio {_mm(geometry.radius)}"
    if isinstance(geometry, Mesh):
        return f"malha {geometry.file}"
    piece = getattr(geometry, "piece", None)
    if piece:
        # Corpo feito de uma peca da oficina (shape: solido).
        return f"peça da oficina `{piece}` (arquivos de impressão em `pecas_3d/`, se pedidos)"
    return str(geometry)


def shopping_list(robot: Robot, library: dict[str, PartBase]) -> ShoppingList:
    bom = bill_of_materials(robot, library)
    by_supplier: dict[str, list[ShoppingLine]] = {}
    unpriced = []
    for line in bom.lines:
        part = library[line.part_id]
        if line.offer is None:
            unpriced.append(
                UnpricedLine(
                    line.part_id, part.manufacturer, part.model, line.quantity, part.datasheet_url
                )
            )
            continue
        offer = line.offer
        by_supplier.setdefault(offer.supplier, []).append(
            ShoppingLine(
                part_id=line.part_id,
                manufacturer=part.manufacturer,
                model=part.model,
                quantity=line.quantity,
                supplier=offer.supplier,
                unit_price=offer.price,
                currency=offer.currency,
                url=offer.url,
                checked_on=offer.checked_on,
            )
        )
    structure = []
    for body in robot.bodies:
        text = describe_geometry(body.geometry)
        if body.mass is not None:
            text += f", {body.mass * 1000:g} g"
        if body.material:
            text += f", material {body.material}"
        structure.append((body.name, text))
    for track in robot.tracks:
        structure.append((track.name, describe_belt(robot, track)))
    return ShoppingList(
        robot=robot.name,
        by_supplier=dict(sorted(by_supplier.items())),
        totals=dict(sorted(bom.cost_by_currency.items())),
        unpriced=unpriced,
        structure=structure,
    )


def to_csv(shopping: ShoppingList) -> str:
    """Uma linha por peca. Pecas sem oferta vem no fim, com fornecedor, preco e
    moeda vazios. Os totais nao entram no CSV (uma linha de total quebraria quem
    soma a coluna); estao no Markdown."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "fornecedor",
            "peca",
            "fabricante",
            "modelo",
            "quantidade",
            "preco_unitario",
            "subtotal",
            "moeda",
            "link",
            "preco_conferido_em",
        ]
    )
    for line in shopping.lines:
        writer.writerow(
            [
                line.supplier,
                line.part_id,
                line.manufacturer,
                line.model,
                line.quantity,
                f"{line.unit_price:.2f}",
                f"{line.subtotal:.2f}",
                line.currency,
                line.url or "",
                line.checked_on.isoformat(),
            ]
        )
    for item in shopping.unpriced:
        writer.writerow(
            [
                "",
                item.part_id,
                item.manufacturer,
                item.model,
                item.quantity,
                "",
                "",
                "",
                item.datasheet_url or "",
                "",
            ]
        )
    return out.getvalue()


def _money(totals: dict[str, float]) -> str:
    return " + ".join(f"{value:.2f} {currency}" for currency, value in sorted(totals.items()))


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def to_markdown(shopping: ShoppingList) -> str:
    lines = [f"# Lista de compras: {shopping.robot}", ""]
    if not shopping.by_supplier:
        lines += ["Nenhuma peça deste robô tem oferta registrada na biblioteca.", ""]
    for supplier, items in shopping.by_supplier.items():
        lines += [
            f"## {supplier}",
            "",
            "| Peça | Modelo | Qtd | Preço unitário | Subtotal | Conferido em | Link |",
            "|---|---|---:|---:|---:|---|---|",
        ]
        for line in items:
            link = f"[comprar]({line.url})" if line.url else "sem link"
            lines.append(
                f"| `{line.part_id}` | {_cell(line.manufacturer)} {_cell(line.model)} | "
                f"{line.quantity} | {line.unit_price:.2f} {line.currency} | "
                f"{line.subtotal:.2f} {line.currency} | {line.checked_on.isoformat()} | {link} |"
            )
        lines += ["", f"Total em {supplier}: {_money(shopping.supplier_totals(supplier))}", ""]
    if shopping.totals:
        lines += ["## Total", ""]
        lines += [f"- {value:.2f} {currency}" for currency, value in shopping.totals.items()]
        lines.append("")
        if len(shopping.totals) > 1:
            lines += ["Moedas diferentes não são convertidas nem somadas.", ""]
        lines += [
            "Preço é o que estava no site do fornecedor na data indicada; frete e impostos "
            "não entram.",
            "",
        ]
    if shopping.unpriced:
        lines += [
            "## Peças sem preço",
            "",
            "A biblioteca não tem oferta para estas peças. Elas não entram em nenhum total.",
            "",
        ]
        for item in shopping.unpriced:
            sheet = f" ([datasheet]({item.datasheet_url}))" if item.datasheet_url else ""
            lines.append(
                f"- {item.quantity} x `{item.part_id}`: {item.manufacturer} {item.model}{sheet}"
            )
        lines.append("")
    if shopping.structure:
        lines += [
            "## Estrutura (fabricar ou escolher)",
            "",
            "Corpos descritos no arquivo do robô por cotas de projeto. Não são peças da "
            "biblioteca, não têm fornecedor e não entram em nenhum total.",
            "",
        ]
        lines += [f"- `{name}`: {text}" for name, text in shopping.structure]
        lines.append("")
    return "\n".join(lines)
