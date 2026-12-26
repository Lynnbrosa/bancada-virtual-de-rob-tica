"""Telemetria do robo fisico: o formato, os leitores de arquivo e os leitores ao vivo.

Uma amostra traz o que o robo consegue medir sozinho:

  tempo (s), tensao do barramento (V), corrente da bateria (A), contagens de
  encoder por roda, IMU (forca especifica em m/s^2 e velocidade angular em rad/s,
  no referencial do robo: x para a frente, z para cima) e o ciclo de trabalho
  aplicado a cada motor.

Campo que o robo nao mede fica ausente (None), nunca zero: um zero seria lido
como medida. O ciclo de trabalho aplicado e o que permite repetir o mesmo ensaio
na simulacao (twin/simulate.py); sem ele a calibracao precisa receber o comando.

Arquivos: CSV (uma amostra por linha, cabecalho com os nomes das colunas) ou JSON
lines (um objeto por linha). Ao vivo: quadros do protocolo da Fase 3
(firmware/protocol.py) pela serial, por UDP ou por TCP.

O que o protocolo da Fase 3 carrega e o que falta:
  - o quadro de telemetria da Fase 3 (0x81) traz tempo, ciclo de trabalho,
    velocidade das rodas medida pelo firmware e a tensao do barramento em
    contagens do ADC. NAO traz corrente, contagens de encoder nem IMU. O leitor
    preenche o que existe e deixa o resto ausente.
  - o quadro completo (0x83, definido aqui e em firmware/core/protocol.h) tem
    lugar para todos os campos. O firmware em firmware/core o emite quando o PC
    pede (MSG_TELEMETRY_SELECT), com o que a HAL dele tem: contagens de encoder,
    ciclo de trabalho e a contagem bruta do ADC do barramento
    (FIELD_BUS_ADC_RAW). Corrente e IMU nao tem sensor na HAL: saem sem o bit e
    o leitor os deixa ausentes. Testado com o firmware compilado para o PC
    (tests/test_twin_firmware.py); em placa, nao.

Regra do DRY_RUN (a mesma da Fase 3): porta serial e socket contam como sistema
externo. Com BANCADA_DRY_RUN no padrao (ligado) nada e aberto; `open_telemetry`
cai para o arquivo gravado e avisa.
"""

from __future__ import annotations

import csv
import json
import socket
import struct
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bancada.firmware import protocol
from bancada.firmware.config import BusAdc
from bancada.firmware.hil import SerialTransport, Transport, dry_run

# De onde veio a telemetria. So a de um robo de verdade pode virar valor `medido`
# na biblioteca (twin/library_update.py).
ORIGIN_ROBOT = "robo"
ORIGIN_SYNTHETIC = "sintetica"
ORIGIN_UNKNOWN = "desconhecida"

# Quadro de telemetria completa. Mesmo enquadramento da Fase 3
# (0xA5 | tipo | tamanho | carga | crc8), tipo novo. Carga, little-endian:
#   uint32 tempo em microssegundos (da a volta em 71,6 min; o leitor desfaz a volta)
#   uint8  n (motores)
#   uint8  campos presentes (bits FIELD_*)
#   n x int32   contagens de encoder
#   n x float32 ciclo de trabalho aplicado (-1 a 1)
#   float32 tensao do barramento (V)
#   float32 corrente da bateria (A)
#   3 x float32 forca especifica (m/s^2)
#   3 x float32 velocidade angular (rad/s)
# Tamanho: 38 + 8 n bytes; com o limite de 96 bytes do quadro, n <= 7.
MSG_TWIN_TELEMETRY = 0x83
FIELD_BUS_VOLTAGE = 0x01
FIELD_CURRENT = 0x02
FIELD_ENCODER = 0x04
FIELD_ACCEL = 0x08
FIELD_GYRO = 0x10
FIELD_DUTY = 0x20
# O campo da tensao leva a contagem bruta do ADC 0, nao volts: e o que o firmware
# (firmware/core/control.cpp) emite, porque ele nao conhece o divisor de tensao.
# O FrameReader converte com o `bus_adc` do arquivo de controle.
FIELD_BUS_ADC_RAW = 0x40
# PC -> firmware: escolhe o quadro de telemetria. Carga: uint8, 0 = 0x81, 1 = 0x83.
MSG_TELEMETRY_SELECT = 0x04
MAX_TWIN_MOTORS = (protocol.MAX_PAYLOAD - 38) // 8


class TelemetryError(RuntimeError):
    pass


@dataclass(frozen=True)
class Sample:
    """Uma amostra. Tudo em SI. None = o robo nao mediu."""

    time: float
    bus_voltage: float | None = None
    current: float | None = None
    encoder: tuple[int, ...] | None = None
    accel: tuple[float, float, float] | None = None
    gyro: tuple[float, float, float] | None = None
    duty: tuple[float, ...] | None = None
    # Velocidade das rodas calculada pelo proprio firmware (quadro 0x81), rad/s.
    wheel_speed: tuple[float, ...] | None = None


@dataclass
class Telemetry:
    """Um ensaio inteiro em colunas. Coluna ausente = None."""

    time: np.ndarray  # (n,) s, estritamente crescente
    bus_voltage: np.ndarray | None = None  # (n,) V
    current: np.ndarray | None = None  # (n,) A, corrente da bateria
    encoder: np.ndarray | None = None  # (n, rodas) contagens
    accel: np.ndarray | None = None  # (n, 3) m/s^2
    gyro: np.ndarray | None = None  # (n, 3) rad/s
    duty: np.ndarray | None = None  # (n, motores)
    wheel_speed: np.ndarray | None = None  # (n, rodas) rad/s
    origin: str = ORIGIN_UNKNOWN
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.time = np.asarray(self.time, dtype=float)
        if self.time.ndim != 1 or len(self.time) < 2:
            raise TelemetryError("a telemetria precisa de pelo menos duas amostras")
        if not np.all(np.isfinite(self.time)):
            raise TelemetryError("o tempo da telemetria tem valor que não é número")
        if np.any(np.diff(self.time) <= 0):
            raise TelemetryError("o tempo da telemetria precisa ser estritamente crescente")
        for name in COLUMNS:
            column = getattr(self, name)
            if column is None:
                continue
            column = np.asarray(column, dtype=np.int64 if name == "encoder" else float)
            if len(column) != len(self.time):
                raise TelemetryError(f"coluna '{name}' tem tamanho diferente do tempo")
            if name in ("accel", "gyro") and column.shape[1:] != (3,):
                raise TelemetryError(f"coluna '{name}' precisa de três eixos (x, y e z)")
            if not np.all(np.isfinite(column)):
                raise TelemetryError(
                    f"coluna '{name}' tem valor que não é número; deixe vazio o que não foi medido"
                )
            setattr(self, name, column)

    @property
    def period(self) -> float:
        """Periodo de amostragem (mediana dos intervalos), s."""
        return float(np.median(np.diff(self.time)))

    def samples(self) -> Iterator[Sample]:
        for k in range(len(self.time)):
            values = {}
            for name in COLUMNS:
                column = getattr(self, name)
                if column is None:
                    continue
                if column.ndim == 1:
                    values[name] = float(column[k])
                elif name == "encoder":
                    values[name] = tuple(int(c) for c in column[k])
                else:
                    values[name] = tuple(float(c) for c in column[k])
            yield Sample(time=float(self.time[k]), **values)


COLUMNS = ("bus_voltage", "current", "encoder", "accel", "gyro", "duty", "wheel_speed")
_SCALAR = ("bus_voltage", "current")


def from_samples(
    samples: Iterable[Sample], origin: str = ORIGIN_UNKNOWN, notes: Sequence[str] = ()
) -> Telemetry:
    """Junta amostras em colunas. Uma coluna so existe se TODAS as amostras a trazem:
    coluna com buracos seria interpolada por quem compara, e isso inventaria dado."""
    rows = list(samples)
    if len(rows) < 2:
        raise TelemetryError("a telemetria precisa de pelo menos duas amostras")
    columns = {}
    dropped = []
    for name in COLUMNS:
        values = [getattr(row, name) for row in rows]
        present = sum(v is not None for v in values)
        if present == len(values):
            columns[name] = np.array(values)
        elif present:
            dropped.append(name)
    notes = list(notes)
    if dropped:
        notes.append(
            "colunas descartadas por terem amostras sem valor: " + ", ".join(sorted(dropped))
        )
    return Telemetry(time=np.array([r.time for r in rows]), origin=origin, notes=notes, **columns)


# --- arquivos -----------------------------------------------------------------

_AXES = ("x", "y", "z")


def write_csv(telemetry: Telemetry, path: Path) -> None:
    """CSV com cabecalho. Colunas: t_s, bus_v, current_a, enc_<i>, acc_x..z,
    gyr_x..z, duty_<i>, speed_<i>. Linhas com '#' no inicio sao comentario; a
    origem vai num comentario '# origem: ...'."""
    header = ["t_s"]
    blocks = []
    for name, prefix in (("bus_voltage", "bus_v"), ("current", "current_a")):
        column = getattr(telemetry, name)
        if column is not None:
            header.append(prefix)
            blocks.append(column.reshape(-1, 1))
    for name, prefix in (
        ("encoder", "enc"),
        ("accel", "acc"),
        ("gyro", "gyr"),
        ("duty", "duty"),
        ("wheel_speed", "speed"),
    ):
        column = getattr(telemetry, name)
        if column is None:
            continue
        labels = _AXES if name in ("accel", "gyro") else range(column.shape[1])
        header += [f"{prefix}_{label}" for label in labels]
        blocks.append(column)
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        fh.write(f"# origem: {telemetry.origin}\n")
        for note in telemetry.notes:
            fh.write(f"# nota: {note}\n")
        writer = csv.writer(fh)
        writer.writerow(header)
        for k, t in enumerate(telemetry.time):
            row = [repr(float(t))]
            for block in blocks:
                row += [
                    str(int(v)) if block.dtype.kind == "i" else repr(float(v)) for v in block[k]
                ]
            writer.writerow(row)


def _cell(text: str) -> float | None:
    text = text.strip()
    return float(text) if text else None


def read_csv(path: Path) -> Telemetry:
    origin, notes, lines = ORIGIN_UNKNOWN, [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            key, _, value = line[1:].partition(":")
            if key.strip() == "origem":
                origin = value.strip()
            elif key.strip() == "nota":
                notes.append(value.strip())
            continue
        if line.strip():
            lines.append(line)
    reader = csv.reader(lines)
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration:
        raise TelemetryError(f"{path}: arquivo sem cabecalho") from None
    if "t_s" not in header:
        raise TelemetryError(f"{path}: falta a coluna t_s (tempo em segundos)")
    known = ("t_s", "bus_v", "current_a")
    prefixes = {
        "enc": "encoder",
        "acc": "accel",
        "gyr": "gyro",
        "duty": "duty",
        "speed": "wheel_speed",
    }
    groups: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        if name in known:
            continue
        prefix = name.split("_", 1)[0]
        if prefix not in prefixes or "_" not in name:
            raise TelemetryError(f"{path}: coluna desconhecida '{name}'")
        groups.setdefault(prefixes[prefix], []).append(index)
    # A ordem das colunas no arquivo e livre: quem diz o eixo ou a roda e o rotulo.
    for name, indexes in groups.items():
        labels = [header[i].split("_", 1)[1] for i in indexes]
        if name in ("accel", "gyro"):
            wanted = list(_AXES)
            if sorted(labels) != wanted:
                raise TelemetryError(f"{path}: '{name}' precisa das tres colunas x, y e z")
        else:
            wanted = [str(i) for i in range(len(labels))]
            if sorted(labels) != sorted(wanted):
                raise TelemetryError(
                    f"{path}: colunas de '{name}' precisam ser numeradas de 0 a {len(labels) - 1}"
                )
        groups[name] = [indexes[labels.index(label)] for label in wanted]
    samples = []
    for number, row in enumerate(reader, start=2):
        if len(row) != len(header):
            raise TelemetryError(f"{path}: linha {number} tem {len(row)} colunas")
        cells = [_cell(c) for c in row]
        t = cells[header.index("t_s")]
        if t is None:
            raise TelemetryError(f"{path}: linha {number} sem tempo")
        values: dict = {}
        if "bus_v" in header:
            values["bus_voltage"] = cells[header.index("bus_v")]
        if "current_a" in header:
            values["current"] = cells[header.index("current_a")]
        for name, indexes in groups.items():
            group = [cells[i] for i in indexes]
            if any(v is None for v in group):
                values[name] = None
            elif name == "encoder":
                values[name] = tuple(int(v) for v in group)
            else:
                values[name] = tuple(group)
        samples.append(Sample(time=t, **values))
    return from_samples(samples, origin, notes)


_JSON_KEYS = {
    "bus_v": "bus_voltage",
    "current_a": "current",
    "enc": "encoder",
    "accel": "accel",
    "gyro": "gyro",
    "duty": "duty",
    "speed": "wheel_speed",
}


def sample_to_json(sample: Sample) -> dict:
    out: dict = {"t": sample.time}
    for key, name in _JSON_KEYS.items():
        value = getattr(sample, name)
        if value is not None:
            out[key] = list(value) if isinstance(value, tuple) else value
    return out


def sample_from_json(data: dict) -> Sample:
    unknown = set(data) - set(_JSON_KEYS) - {"t"}
    if unknown or "t" not in data:
        raise TelemetryError(f"amostra mal formada: {data}")
    values: dict = {}
    for key, name in _JSON_KEYS.items():
        value = data.get(key)
        if value is None:
            continue
        if name in _SCALAR:
            values[name] = float(value)
        elif name == "encoder":
            values[name] = tuple(int(v) for v in value)
        else:
            values[name] = tuple(float(v) for v in value)
    return Sample(time=float(data["t"]), **values)


def write_jsonl(telemetry: Telemetry, path: Path) -> None:
    """JSON lines: a primeira linha e {"meta": {...}}; depois uma amostra por linha,
    com as chaves t, bus_v, current_a, enc, accel, gyro, duty, speed."""
    with Path(path).open("w", encoding="utf-8") as fh:
        meta = {"origem": telemetry.origin, "notas": telemetry.notes}
        fh.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for sample in telemetry.samples():
            fh.write(json.dumps(sample_to_json(sample)) + "\n")


def read_jsonl(path: Path) -> Telemetry:
    origin, notes, samples = ORIGIN_UNKNOWN, [], []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as error:
            raise TelemetryError(f"{path}: linha {number} nao e JSON: {error}") from error
        if "meta" in data:
            origin = data["meta"].get("origem", origin)
            notes = list(data["meta"].get("notas", []))
            continue
        samples.append(sample_from_json(data))
    return from_samples(samples, origin, notes)


def read_telemetry(path: Path) -> Telemetry:
    """Le CSV (.csv) ou JSON lines (.jsonl, .ndjson)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv(path)
    if suffix in (".jsonl", ".ndjson"):
        return read_jsonl(path)
    raise TelemetryError(f"{path}: formato desconhecido (use .csv ou .jsonl)")


# --- quadros --------------------------------------------------------------------


def encode_twin_telemetry(sample: Sample, motors: int) -> bytes:
    """Quadro 0x83 de uma amostra, com todos os campos que ela tiver. O firmware em
    firmware/core emite o mesmo quadro com os campos que a HAL dele mede; esta
    funcao serve aos testes e a fontes que mecam mais (corrente, IMU)."""
    if not 0 < motors <= MAX_TWIN_MOTORS:
        raise TelemetryError(f"o quadro leva de 1 a {MAX_TWIN_MOTORS} motores")
    fields = 0
    for name, bit in (
        ("bus_voltage", FIELD_BUS_VOLTAGE),
        ("current", FIELD_CURRENT),
        ("encoder", FIELD_ENCODER),
        ("accel", FIELD_ACCEL),
        ("gyro", FIELD_GYRO),
        ("duty", FIELD_DUTY),
    ):
        if getattr(sample, name) is not None:
            fields |= bit
    for name in ("encoder", "duty"):
        value = getattr(sample, name)
        if value is not None and len(value) != motors:
            raise TelemetryError(f"'{name}' tem {len(value)} valores para {motors} motores")
    # Mesma volta de 32 bits do contador de encoder do hardware (protocol._wrap_i32).
    counts = [(c + 2**31) % 2**32 - 2**31 for c in (sample.encoder or (0,) * motors)]
    payload = struct.pack(
        f"<IBB{motors}i{motors}f8f",
        round(sample.time * 1e6) & 0xFFFFFFFF,
        motors,
        fields,
        *counts,
        *(sample.duty or (0.0,) * motors),
        sample.bus_voltage or 0.0,
        sample.current or 0.0,
        *(sample.accel or (0.0, 0.0, 0.0)),
        *(sample.gyro or (0.0, 0.0, 0.0)),
    )
    return protocol.encode_frame(MSG_TWIN_TELEMETRY, payload)


def encode_telemetry_select(twin: bool, every: int | None = None) -> bytes:
    """Quadro que pede ao firmware a telemetria completa (0x83) ou a da Fase 3 (0x81).
    `every`: um quadro a cada N passos de controle (0 desliga); None nao mexe no que
    a configuracao do firmware ja diz."""
    payload = bytes([1 if twin else 0])
    if every is not None:
        if not 0 <= every <= 0xFFFF:
            raise TelemetryError("o divisor da telemetria vai de 0 a 65535")
        payload += struct.pack("<H", every)
    return protocol.encode_frame(MSG_TELEMETRY_SELECT, payload)


def twin_bus_adc_raw(payload: bytes) -> int | None:
    """Contagem bruta do ADC do barramento num quadro 0x83, ou None se o quadro
    traz volts (ou nada) nesse campo."""
    n, fields = struct.unpack_from("<BB", payload, 4)
    if not fields & FIELD_BUS_ADC_RAW:
        return None
    return round(struct.unpack_from("<f", payload, 6 + 8 * n)[0])


def decode_twin_telemetry(payload: bytes) -> tuple[int, Sample]:
    """Devolve (tempo em microssegundos, ainda com a volta de 32 bits; amostra com
    time = 0). Quem desfaz a volta do relogio e o FrameReader. Com FIELD_BUS_ADC_RAW
    a tensao fica ausente aqui: ver twin_bus_adc_raw."""
    try:
        time_us, n, fields = struct.unpack_from("<IBB", payload)
        values = struct.unpack_from(f"<{n}i{n}f8f", payload, 6)
    except struct.error as error:
        raise TelemetryError(f"quadro de telemetria curto demais: {error}") from error
    counts, duty, rest = values[:n], values[n : 2 * n], values[2 * n :]
    return time_us, Sample(
        time=0.0,
        bus_voltage=rest[0] if fields & FIELD_BUS_VOLTAGE else None,
        current=rest[1] if fields & FIELD_CURRENT else None,
        encoder=tuple(counts) if fields & FIELD_ENCODER else None,
        accel=tuple(rest[2:5]) if fields & FIELD_ACCEL else None,
        gyro=tuple(rest[5:8]) if fields & FIELD_GYRO else None,
        duty=tuple(duty) if fields & FIELD_DUTY else None,
    )


def adc_to_voltage(raw: int, adc: BusAdc) -> float:
    """Inverso da conversao de firmware/loop.py (_adc_raw):
    contagem = V / V_fundo_de_escala * (2^bits - 1)."""
    return raw * adc.full_scale / (2**adc.bits - 1)


# Quadros atrasados seguidos que indicam placa reiniciada, e nao UDP fora de ordem
# (convencao: a rede troca a ordem de um ou outro, o reinicio atrasa todos).
RESTART_FRAMES = 5


class FrameReader:
    """Transforma bytes de uma ligacao (serial, UDP, TCP ou uma fonte em memoria)
    em amostras. Entende o quadro completo (0x83) e o de telemetria da Fase 3
    (0x81), que traz so tempo, ciclo de trabalho, velocidade e ADC do barramento.

    `bus_adc` e a descricao do ADC no arquivo de controle; sem ela a contagem do
    ADC (quadro 0x81, ou 0x83 com FIELD_BUS_ADC_RAW) nao vira volts e a tensao fica
    ausente.
    """

    def __init__(self, transport: Transport, bus_adc: BusAdc | None = None) -> None:
        self.transport = transport
        self.bus_adc = bus_adc
        self._parser = protocol.FrameParser()
        self._last_us: int | None = None
        self._wraps = 0
        self.ignored = 0  # quadros de outros tipos
        self.late = 0  # quadros com tempo anterior ao ultimo aceito, descartados
        self._late_run = 0  # atrasados seguidos
        self._pending: list[Sample] = []  # lidas por read() alem do pedido

    @property
    def crc_errors(self) -> int:
        return self._parser.crc_errors

    def _seconds(self, time_us: int) -> float | None:
        # O relogio de 32 bits em microssegundos da a volta a cada 2^32 us, e a volta
        # e um salto para tras de quase 2^32. Um recuo menor que meia volta e quadro
        # fora de ordem (UDP) ou placa reiniciada: tratar como volta somaria 71,6 min
        # ao relogio. Devolve None e o quadro e descartado; muitos seguidos sao erro,
        # senao o leitor ficaria mudo ate o relogio novo passar do antigo.
        if self._last_us is not None and time_us < self._last_us:
            if self._last_us - time_us < 2**31:
                self.late += 1
                self._late_run += 1
                if self._late_run >= RESTART_FRAMES:
                    raise TelemetryError(
                        "o relógio da placa voltou para trás: ela reiniciou no meio do ensaio. "
                        "Comece o ensaio de novo"
                    )
                return None
            self._wraps += 1
        self._last_us = time_us
        self._late_run = 0
        return (time_us + self._wraps * 2**32) * 1e-6

    def request_twin_telemetry(self, every: int | None = 1) -> bool:
        """Pede ao firmware o quadro completo (0x83), um a cada `every` passos de
        controle (o firmware da placa sobe sem emitir telemetria; None deixa o
        divisor como esta). Devolve False numa ligacao so de leitura (UDP, TCP): ai
        o robo tem que ja estar emitindo o quadro certo."""
        try:
            self.transport.write(encode_telemetry_select(True, every))
        except TelemetryError:
            return False
        return True

    def poll(self, size: int = 4096) -> list[Sample]:
        """Le o que chegou (sem esperar) e devolve as amostras completas."""
        samples = []
        for frame in self._parser.feed(self.transport.read(size)):
            if frame.type == MSG_TWIN_TELEMETRY:
                time_us, sample = decode_twin_telemetry(frame.payload)
                seconds = self._seconds(time_us)
                if seconds is None:
                    continue
                values = {name: getattr(sample, name) for name in COLUMNS}
                raw = twin_bus_adc_raw(frame.payload)
                if raw is not None and self.bus_adc is not None:
                    values["bus_voltage"] = adc_to_voltage(raw, self.bus_adc)
                samples.append(Sample(time=seconds, **values))
            elif frame.type == protocol.MSG_TELEMETRY:
                old = protocol.decode_telemetry(frame.payload)
                seconds = self._seconds(old.time_us)
                if seconds is None:
                    continue
                voltage = adc_to_voltage(old.adc0, self.bus_adc) if self.bus_adc else None
                samples.append(
                    Sample(
                        time=seconds,
                        bus_voltage=voltage,
                        duty=tuple(old.duty),
                        wheel_speed=tuple(old.speed),
                    )
                )
            else:
                self.ignored += 1
        return samples

    def read(self, count: int, idle_timeout: float = 5.0) -> list[Sample]:
        """Junta `count` amostras. Desiste se ficar `idle_timeout` segundos sem chegar
        nenhuma, para nao ficar preso numa ligacao muda. O que chegar alem de
        `count` fica guardado para a proxima chamada: nenhuma amostra e perdida."""
        samples, self._pending = self._pending, []
        last = time.monotonic()
        while True:
            if len(samples) >= count:
                self._pending = samples[count:]
                return samples[:count]
            if time.monotonic() - last > idle_timeout:
                break
            new = self.poll()
            if new:
                last = time.monotonic()
            samples.extend(new)
        self._pending = samples
        raise TelemetryError(
            f"so chegaram {len(samples)} de {count} amostras; confira a ligacao e se o "
            "firmware esta emitindo telemetria"
            + (f" ({self.late} quadros com relogio atrasado: a placa reiniciou?)" * bool(self.late))
        )


# --- ligacoes ao vivo ------------------------------------------------------------


def _refuse_if_dry_run(what: str) -> None:
    if dry_run():
        raise TelemetryError(
            f"BANCADA_DRY_RUN está ligado (padrão): {what} não é aberto. Para ler o robô "
            "ao vivo, rode com BANCADA_DRY_RUN=false"
        )


class UdpTransport:
    """Escuta datagramas UDP numa porta local (o robo envia para o PC na rede local)."""

    def __init__(self, port: int, host: str = "0.0.0.0", timeout: float = 0.05) -> None:
        _refuse_if_dry_run("o socket UDP")
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.settimeout(timeout)
        self._socket.bind((host, port))

    def write(self, data: bytes) -> int:
        raise TelemetryError("a telemetria por UDP é só de leitura")

    def read(self, size: int = 4096) -> bytes:
        try:
            return self._socket.recvfrom(max(size, 2048))[0]
        except TimeoutError:
            return b""

    def close(self) -> None:
        self._socket.close()


class TcpTransport:
    """Conecta num servidor TCP do robo (host e porta na rede local)."""

    def __init__(self, host: str, port: int, timeout: float = 0.05) -> None:
        _refuse_if_dry_run("o socket TCP")
        self._socket = socket.create_connection((host, port), timeout=5.0)
        self._socket.settimeout(timeout)

    def write(self, data: bytes) -> int:
        raise TelemetryError("a telemetria por TCP é só de leitura")

    def read(self, size: int = 4096) -> bytes:
        try:
            return self._socket.recv(size)
        except TimeoutError:
            return b""

    def close(self) -> None:
        self._socket.close()


def open_transport(address: str) -> Transport:
    """Abre a ligacao descrita por `address`:

      serial:COM7  ou  serial:/dev/ttyACM0[@921600]
      udp:9000                (escuta na porta local 9000)
      tcp:192.168.0.50:9000   (conecta no robo)

    Sempre recusa com BANCADA_DRY_RUN ligado.
    """
    kind, _, rest = address.partition(":")
    if kind == "serial" and rest:
        port, _, baud = rest.partition("@")
        _refuse_if_dry_run("a porta serial")
        try:
            return SerialTransport(port, int(baud) if baud else 921600)
        except Exception as error:  # HilError (sem pyserial) ou erro da porta
            raise TelemetryError(str(error)) from error
    if kind == "udp" and rest.isdigit():
        return UdpTransport(int(rest))
    if kind == "tcp" and ":" in rest:
        host, _, port = rest.rpartition(":")
        if host and port.isdigit():
            return TcpTransport(host, int(port))
    raise TelemetryError(
        f"endereço de telemetria mal escrito: '{address}' "
        "(use serial:PORTA, udp:PORTA ou tcp:HOST:PORTA)"
    )


@dataclass
class Opened:
    telemetry: Telemetry
    live: bool
    warning: str | None = None


def open_telemetry(
    address: str | None,
    *,
    recorded: Path | None = None,
    samples: int = 1000,
    bus_adc: BusAdc | None = None,
) -> Opened:
    """Telemetria de um ensaio: ao vivo se `address` for dado e BANCADA_DRY_RUN=false;
    senao, do arquivo gravado, com o aviso de que nada foi aberto."""
    if address is not None and not dry_run():
        transport = open_transport(address)
        try:
            reader = FrameReader(transport, bus_adc)
            reader.request_twin_telemetry()
            rows = reader.read(samples)
        finally:
            transport.close()
        return Opened(from_samples(rows, ORIGIN_ROBOT, [f"lido ao vivo de {address}"]), True)
    if recorded is None:
        raise TelemetryError(
            "BANCADA_DRY_RUN está ligado (padrão) e não há arquivo gravado: nada a ler. "
            "Passe um arquivo de telemetria ou rode com BANCADA_DRY_RUN=false"
        )
    warning = None
    if address is not None:
        warning = (
            f"BANCADA_DRY_RUN está ligado (padrão): '{address}' não foi aberto; "
            f"usando o arquivo gravado {recorded}"
        )
    return Opened(read_telemetry(recorded), False, warning)
