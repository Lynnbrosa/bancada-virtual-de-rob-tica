"""Gemeo digital (Fase 9): telemetria do robo fisico, comparacao com a simulacao,
calibracao dos parametros incertos e proposta de atualizacao da biblioteca."""

from bancada.twin.calibrate import Calibration, Parameter, calibrate, default_parameters
from bancada.twin.compare import Comparison, compare, estimate_delay
from bancada.twin.library_update import Proposal, propose, write_proposals
from bancada.twin.live import side_by_side
from bancada.twin.simulate import simulate_telemetry
from bancada.twin.telemetry import (
    FrameReader,
    Sample,
    Telemetry,
    open_telemetry,
    read_telemetry,
)

__all__ = [
    "Calibration",
    "Comparison",
    "FrameReader",
    "Parameter",
    "Proposal",
    "Sample",
    "Telemetry",
    "calibrate",
    "compare",
    "default_parameters",
    "estimate_delay",
    "open_telemetry",
    "propose",
    "read_telemetry",
    "side_by_side",
    "simulate_telemetry",
    "write_proposals",
]
