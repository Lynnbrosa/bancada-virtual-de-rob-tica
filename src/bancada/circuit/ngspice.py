"""Ponte propria para o ngspice, por subprocesso em modo batch (decisao D2).

Sem PySpice (parado e GPL). O caminho e curto e auditavel:

    1. grava a netlist num diretorio temporario;
    2. roda `ngspice -b -r saida.raw -o saida.log circuito.cir` com esse
       diretorio como pasta de trabalho (nenhum caminho do Windows entra na netlist);
    3. le o arquivo raw de volta em vetores numpy.

Formato do arquivo raw (manual do ngspice, "Rawfile format"; e o mesmo do
SPICE3): cabecalho de texto com "Plotname:", "Flags:", "No. Variables:",
"No. Points:" e a lista "Variables:"; depois "Binary:" (float64 nativos, ponto
a ponto, duas por valor quando "Flags: complex") ou "Values:" (texto). Um
arquivo pode trazer varias analises seguidas. O leitor aceita as duas formas.

So `settings_from_env` le variavel de ambiente; o resto recebe argumentos.

O modo de passo travado (ngspice como biblioteca, por ctypes) nao esta aqui.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ENV_EXECUTABLE = "BANCADA_NGSPICE"
ENV_TIMEOUT = "BANCADA_NGSPICE_TIMEOUT_S"
DEFAULT_TIMEOUT_S = 60.0
# No Windows o pacote oficial traz `ngspice_con.exe` (console) alem de
# `ngspice.exe` (janela); para o modo batch o de console vem primeiro.
EXECUTABLE_NAMES = (
    ("ngspice_con", "ngspice") if sys.platform == "win32" else ("ngspice", "ngspice_con")
)


class NgspiceError(RuntimeError):
    """O ngspice rodou e falhou, ou devolveu uma saida que nao da para ler."""


class NgspiceNotFound(NgspiceError):
    """Nao ha executavel do ngspice."""


@dataclass(frozen=True)
class NgspiceSettings:
    executable: Path
    timeout_s: float


@dataclass(frozen=True)
class Plot:
    """Uma analise do arquivo raw. O primeiro vetor e a escala (tempo ou frequencia)."""

    name: str  # "Operating Point", "Transient Analysis", "AC Analysis"
    is_complex: bool
    names: tuple[str, ...]  # nomes canonicos, em minusculas: "time", "v(out)", "i(v1)"
    vectors: dict[str, np.ndarray]

    def vector(self, name: str) -> np.ndarray:
        key = canonical_name(name)
        if key not in self.vectors:
            raise NgspiceError(
                f"a análise '{self.name}' não tem o vetor '{name}'; tem: {', '.join(self.names)}"
            )
        return self.vectors[key]

    @property
    def scale(self) -> np.ndarray:
        return self.vectors[self.names[0]]


@dataclass(frozen=True)
class NgspiceResult:
    plots: tuple[Plot, ...]
    log: str

    def plot(self, kind: str) -> Plot:
        """A analise cujo nome contem `kind` ("operating", "transient", "ac")."""
        wanted = kind.lower()
        for plot in self.plots:
            if wanted in plot.name.lower():
                return plot
        names = ", ".join(p.name for p in self.plots) or "nenhuma"
        raise NgspiceError(f"o ngspice não devolveu a análise '{kind}'; devolveu: {names}")


def canonical_name(name: str) -> str:
    """Nome unico por vetor. O ngspice escreve tensao de no como "v(out)" ou so
    "out", e corrente de fonte como "i(v1)" ou "v1#branch", conforme a versao e
    o caminho de saida. Aqui tudo vira "v(out)" e "i(v1)", em minusculas."""
    n = name.strip().lower()
    if n.endswith("#branch"):
        return f"i({n[: -len('#branch')]})"
    if n in ("time", "frequency") or "(" in n:
        return n
    return f"v({n})"


def find_executable(explicit: str | None = None, path: str | None = None) -> Path | None:
    """Caminho do ngspice: o `explicit` (se existir) ou o primeiro no PATH."""
    if explicit:
        candidate = Path(explicit)
        if candidate.is_file():
            return candidate
        found = shutil.which(explicit, path=path)
        return Path(found) if found else None
    for name in EXECUTABLE_NAMES:
        found = shutil.which(name, path=path)
        if found:
            return Path(found)
    return None


def settings_from_env(environ: dict[str, str] | None = None) -> NgspiceSettings:
    """Le BANCADA_NGSPICE (executavel) e BANCADA_NGSPICE_TIMEOUT_S (segundos)."""
    env = os.environ if environ is None else environ
    explicit = env.get(ENV_EXECUTABLE) or None
    executable = find_executable(explicit, path=env.get("PATH"))
    if executable is None:
        where = (
            f"a variável {ENV_EXECUTABLE} aponta para '{explicit}', que não existe"
            if explicit
            else f"não há 'ngspice' no PATH e a variável {ENV_EXECUTABLE} não está definida"
        )
        raise NgspiceNotFound(
            f"ngspice não encontrado: {where}. Instale o ngspice (no Linux: "
            "'sudo apt-get install ngspice'; no Windows: pacote oficial em "
            f"ngspice.sourceforge.io) ou aponte {ENV_EXECUTABLE} para o executável. "
            "Sem ele a simulação de circuito não roda e nenhum resultado é mostrado."
        )
    raw_timeout = env.get(ENV_TIMEOUT)
    if raw_timeout is None or raw_timeout == "":
        timeout = DEFAULT_TIMEOUT_S
    else:
        try:
            timeout = float(raw_timeout)
        except ValueError:
            timeout = -1.0
        if not timeout > 0:
            raise NgspiceError(
                f"{ENV_TIMEOUT} tem que ser um número de segundos maior que zero "
                f"(veio '{raw_timeout}')"
            )
    return NgspiceSettings(executable=executable, timeout_s=timeout)


def is_available() -> bool:
    """True se ha executavel do ngspice (variavel de ambiente ou PATH)."""
    explicit = os.environ.get(ENV_EXECUTABLE) or None
    return find_executable(explicit) is not None


def batch_command(executable: Path, netlist: str, raw: str, log: str) -> list[str]:
    """Linha de comando do modo batch: -b (sem interacao), -r (arquivo raw),
    -o (log). Com -r as linhas .print e .plot sao ignoradas e todas as analises
    da netlist vao para o arquivo raw."""
    return [str(executable), "-b", "-r", raw, "-o", log, netlist]


def run(netlist_text: str, settings: NgspiceSettings | None = None) -> NgspiceResult:
    """Simula a netlist e devolve os vetores de cada analise."""
    cfg = settings or settings_from_env()
    with tempfile.TemporaryDirectory(prefix="bancada-ngspice-") as tmp:
        work = Path(tmp)
        (work / "circuito.cir").write_text(netlist_text, encoding="ascii", newline="\n")
        command = batch_command(cfg.executable, "circuito.cir", "saida.raw", "saida.log")
        try:
            done = subprocess.run(
                command,
                cwd=work,
                capture_output=True,
                timeout=cfg.timeout_s,
                check=False,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            raise NgspiceError(
                f"o ngspice passou do tempo limite de {cfg.timeout_s:g} s e foi encerrado "
                f"(ajuste {ENV_TIMEOUT})"
            ) from exc
        except OSError as exc:
            raise NgspiceNotFound(f"não foi possível executar '{cfg.executable}': {exc}") from exc
        log_path = work / "saida.log"
        log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        log += done.stdout.decode("utf-8", errors="replace")
        log += done.stderr.decode("utf-8", errors="replace")
        raw_path = work / "saida.raw"
        if done.returncode != 0 or not raw_path.exists():
            raise NgspiceError(
                f"o ngspice terminou com erro (código {done.returncode}). Fim do log:\n{_tail(log)}"
            )
        plots = parse_raw(raw_path.read_bytes())
    if not plots or any(p.scale.size == 0 for p in plots):
        raise NgspiceError(f"o ngspice não gravou nenhuma análise. Fim do log:\n{_tail(log)}")
    return NgspiceResult(plots=plots, log=log)


def _tail(text: str, lines: int = 20) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


def parse_raw(data: bytes) -> tuple[Plot, ...]:
    """Le o conteudo de um arquivo raw (binario ou texto) com uma ou mais analises."""
    plots = []
    pos = 0
    while pos < len(data):
        if not data[pos:].strip():
            break
        plot, pos = _parse_one(data, pos)
        plots.append(plot)
    return tuple(plots)


def _read_line(data: bytes, pos: int) -> tuple[str, int]:
    end = data.find(b"\n", pos)
    if end < 0:
        end = len(data)
    return data[pos:end].decode("utf-8", errors="replace").rstrip("\r"), end + 1


def _parse_one(data: bytes, pos: int) -> tuple[Plot, int]:
    header: dict[str, str] = {}
    declared: list[str] = []
    body = ""
    while pos < len(data):
        line, pos = _read_line(data, pos)
        key, sep, value = line.partition(":")
        key = key.strip().lower()
        if sep and key in ("binary", "values"):
            body = key
            break
        if sep and key == "variables":
            count = int(header["no. variables"])
            for _ in range(count):
                line, pos = _read_line(data, pos)
                # "<indice> <nome> <tipo> [parametros]"
                declared.append(line.split()[1])
        elif sep:
            header[key] = value.strip()
    if not body or "no. points" not in header or not declared:
        raise NgspiceError("arquivo raw do ngspice incompleto ou em formato desconhecido")

    n_var = len(declared)
    n_pts = int(header["no. points"])
    is_complex = "complex" in header.get("flags", "").lower()
    width = 2 if is_complex else 1
    if body == "binary":
        count = n_pts * n_var * width
        end = pos + 8 * count
        if end > len(data):
            raise NgspiceError("arquivo raw do ngspice truncado")
        flat = np.frombuffer(data, dtype="<f8", count=count, offset=pos)
        pos = end
    else:
        flat, pos = _read_ascii_values(data, pos, n_pts, n_var, is_complex)
    table = flat.reshape(n_pts, n_var, width)
    values = table[:, :, 0] + 1j * table[:, :, 1] if is_complex else table[:, :, 0]

    names = tuple(canonical_name(n) for n in declared)
    vectors = {name: np.array(values[:, i]) for i, name in enumerate(names)}
    return Plot(header.get("plotname", ""), is_complex, names, vectors), pos


def _read_ascii_values(
    data: bytes, pos: int, n_pts: int, n_var: int, is_complex: bool
) -> tuple[np.ndarray, int]:
    """Bloco "Values:": por ponto, uma linha "<indice> <valor>" e depois uma
    linha por vetor restante; valor complexo vem como "re,im"."""
    numbers: list[float] = []
    for _ in range(n_pts):
        for i in range(n_var):
            line, pos = _read_line(data, pos)
            while not line.strip():
                if pos >= len(data):
                    raise NgspiceError("arquivo raw do ngspice truncado")
                line, pos = _read_line(data, pos)
            tokens = line.split()
            token = tokens[1] if i == 0 else tokens[0]
            if is_complex:
                re_part, _, im_part = token.partition(",")
                numbers += [float(re_part), float(im_part)]
            else:
                numbers.append(float(token))
    return np.array(numbers, dtype=float), pos


def mean_over_window(time: np.ndarray, values: np.ndarray, start: float, stop: float) -> float:
    """Media no tempo de `values` entre `start` e `stop`.

    Media = (1 / (stop - start)) * integral de v(t) dt, pela regra do trapezio
    sobre os pontos do ngspice (que nao sao igualmente espacados), com os dois
    extremos interpolados linearmente. `np.mean` daria peso errado."""
    t = np.asarray(time, dtype=float)
    v = np.asarray(values, dtype=float)
    if not (t[0] <= start < stop <= t[-1]):
        raise NgspiceError(
            f"janela de média [{start:g}, {stop:g}] s fora do intervalo simulado "
            f"[{t[0]:g}, {t[-1]:g}] s"
        )
    inside = (t > start) & (t < stop)
    tw = np.concatenate(([start], t[inside], [stop]))
    vw = np.concatenate(([np.interp(start, t, v)], v[inside], [np.interp(stop, t, v)]))
    return float(np.sum(0.5 * (vw[1:] + vw[:-1]) * np.diff(tw)) / (stop - start))
