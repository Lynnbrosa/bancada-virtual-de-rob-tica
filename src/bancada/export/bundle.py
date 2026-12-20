"""A entrega: uma pasta com tudo o que e preciso para construir o robo.

    <pasta>/
      LEIA-ME.md               indice e avisos
      compras/                 lista_de_compras.csv e .md
      manual/                  manual.md, manual.html, imagens/
      firmware/                binarios do ESP32-S3, somas sha256, LEIA-ME
      pecas_3d/                pecas para impressao (so com `export_parts`)

As pecas para impressao entram pela funcao passada em `export_parts`; a da casa e
bancada.export.parts.export_pieces (STEP, STL conferido e 3MF de cada peca da
oficina). Sem funcao a pasta nao e criada e o indice diz que ficou de fora.

Nada aqui escreve fora de `out_dir`, e nada e gravado em placa.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bancada.export import shopping
from bancada.export.firmware import FirmwarePackage, package_firmware
from bancada.export.manual import build_manual, write_manual
from bancada.parts.schema import PartBase
from bancada.robot.schema import Robot

# (robo, biblioteca, pasta de destino) -> arquivos gravados: uma lista de caminhos,
# ou um objeto com `files` e `warnings` (bancada.export.parts.PartsExport).
PartsExporter = Callable[[Robot, dict[str, PartBase], Path], Any]


@dataclass
class Delivery:
    folder: Path
    files: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    firmware: FirmwarePackage | None = None
    shopping: shopping.ShoppingList | None = None
    parts: list[Path] | None = None  # None: exportador nao informado


def deliver(
    robot: Robot,
    library: dict[str, PartBase],
    out_dir: Path,
    *,
    base_dir: Path | None = None,
    render: bool = True,
    firmware_environment: str = "robo",
    firmware_build_root: Path | None = None,
    export_parts: PartsExporter | None = None,
) -> Delivery:
    """Gera a pasta de entrega de `robot` em `out_dir` e devolve o que foi gravado.

    `base_dir` e a pasta do arquivo do robo (para malhas relativas).
    `export_parts` e a funcao que grava as pecas para impressao numa pasta e
    devolve os arquivos; uma falha dela vira aviso e nao derruba o resto.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    delivery = Delivery(out_dir)

    # --- lista de compras ---
    listing = shopping.shopping_list(robot, library)
    delivery.shopping = listing
    buy = out_dir / "compras"
    buy.mkdir(exist_ok=True)
    (buy / "lista_de_compras.csv").write_text(
        shopping.to_csv(listing), encoding="utf-8", newline=""
    )
    (buy / "lista_de_compras.md").write_text(shopping.to_markdown(listing), encoding="utf-8")
    delivery.files += [buy / "lista_de_compras.csv", buy / "lista_de_compras.md"]
    if listing.unpriced:
        delivery.warnings.append(
            f"{len(listing.unpriced)} peça(s) sem preço na biblioteca: "
            + ", ".join(item.part_id for item in listing.unpriced)
        )

    # --- manual ---
    manual = build_manual(robot, library, render=render, base_dir=base_dir)
    delivery.files += write_manual(manual, out_dir / "manual")
    delivery.warnings += manual.warnings

    # --- firmware ---
    package = package_firmware(
        out_dir / "firmware", firmware_environment, build_root=firmware_build_root
    )
    delivery.firmware = package
    delivery.files += package.files
    if not package.packaged:
        delivery.warnings.append(f"Firmware fora da entrega: {package.reason}.")
    delivery.warnings += [f"Firmware: {warning}." for warning in package.warnings]

    # --- pecas para impressao ---
    if export_parts is not None:
        folder = out_dir / "pecas_3d"
        folder.mkdir(exist_ok=True)
        try:
            result = export_parts(robot, library, folder)
            delivery.parts = [Path(p) for p in getattr(result, "files", result)]
            delivery.warnings += list(getattr(result, "warnings", []))
        except Exception as error:  # o exportador pode ser de outro modulo
            delivery.parts = []
            delivery.warnings.append(
                f"Peças para impressão fora da entrega: o exportador falhou ({error})."
            )
        delivery.files += delivery.parts

    index = out_dir / "LEIA-ME.md"
    index.write_text(_index(robot, delivery), encoding="utf-8")
    delivery.files.append(index)
    return delivery


def _index(robot: Robot, delivery: Delivery) -> str:
    lines = [
        f"# Entrega: {robot.name}",
        "",
        "| Pasta | Conteúdo |",
        "|---|---|",
        "| `compras/` | Lista de compras por fornecedor (`lista_de_compras.md` e `.csv`) |",
        "| `manual/` | Manual de montagem (`manual.html`, `manual.md`) |",
    ]
    package = delivery.firmware
    if package is not None and package.packaged:
        lines.append(
            f"| `firmware/` | Firmware do ESP32-S3, ambiente `{package.environment}`, com somas "
            "sha256 e instruções |"
        )
    else:
        lines.append("| `firmware/` | Vazia: não havia firmware compilado (veja os avisos) |")
    if delivery.parts is None:
        lines.append("| `pecas_3d/` | Não gerada: a exportação de peças não foi pedida |")
    elif delivery.parts:
        lines.append(f"| `pecas_3d/` | {len(delivery.parts)} arquivo(s) para impressão |")
    else:
        lines.append("| `pecas_3d/` | Vazia (veja os avisos) |")
    if delivery.shopping is not None and delivery.shopping.totals:
        totals = " + ".join(f"{v:.2f} {c}" for c, v in delivery.shopping.totals.items())
        lines += ["", f"Custo das peças com preço: {totals} (moedas não são convertidas)."]
    lines += ["", "## Avisos", ""]
    lines += [f"- {warning}" for warning in delivery.warnings] or ["Nenhum."]
    lines += [
        "",
        "A bancada não grava firmware na placa e não faz pedidos de compra: esta pasta é "
        "só o material para você fazer as duas coisas.",
        "",
    ]
    return "\n".join(lines)
