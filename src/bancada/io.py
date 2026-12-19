"""Leitura dos arquivos de robo e de cenario (YAML ou JSON)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from bancada.firmware.config import ControlConfig
from bancada.robot.schema import Robot
from bancada.scenario.schema import Scenario
from bancada.verdict.schema import Mission


def _read(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)


def load_robot(path: Path) -> Robot:
    return Robot.model_validate(_read(Path(path)))


def load_scenario(path: Path) -> Scenario:
    return Scenario.model_validate(_read(Path(path)))


def load_mission(path: Path) -> Mission:
    return Mission.model_validate(_read(Path(path)))


def load_control(path: Path) -> ControlConfig:
    return ControlConfig.model_validate(_read(Path(path)))
