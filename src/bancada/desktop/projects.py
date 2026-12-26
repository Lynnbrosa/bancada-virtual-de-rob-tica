"""Projetos em disco: abrir, salvar, recentes e rascunho.

Um projeto e uma pasta com robo.yaml, um cenario e missao.yaml. Tres cuidados ao gravar:

- so o arquivo cujo conteudo mudou e regravado, e a versao anterior fica em `<nome>.bak`
  (regravar YAML perde os comentarios de um arquivo escrito a mao);
- a troca e atomica: queda de energia deixa o arquivo antigo ou o novo, nunca metade;
- arquivo alterado por fora desde a abertura nao e sobrescrito sem confirmacao.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import yaml

ROBOT, SCENARIO, MISSION = "robo.yaml", "rampa.yaml", "missao.yaml"
MAX_RECENTS = 10
EXPORT_WIDTH = 100  # largura das linhas, a mesma de /api/export


class ProjectError(Exception):
    """Mensagem pronta para a tela."""


class ProjectConflict(ProjectError):
    """O arquivo mudou no disco depois que o projeto foi aberto."""


def state_dir() -> Path:
    return Path(os.environ.get("BANCADA_STATE_DIR", Path.home() / ".bancada"))


def write_atomic(path: Path, text: str) -> None:
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _plain(value):
    """O documento como o YAML o devolve, para comparar com o que esta no arquivo."""
    return json.loads(json.dumps(value))


def _load(path: Path):
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None


def scenario_name(folder: Path) -> str:
    """O cenario do projeto: rampa.yaml ou o unico YAML com a chave `world`."""
    if (folder / SCENARIO).is_file():
        return SCENARIO
    found = [
        p.name
        for p in sorted((*folder.glob("*.yaml"), *folder.glob("*.yml")))
        if p.name not in (ROBOT, MISSION) and isinstance(d := _load(p), dict) and "world" in d
    ]
    if len(found) > 1:
        raise ProjectError(
            f"há mais de um cenário em '{folder.name}' ({', '.join(found)}) e nenhum se chama "
            f"{SCENARIO}; renomeie o que deve abrir"
        )
    return found[0] if found else SCENARIO


def linked_files(doc: dict) -> list[str]:
    """Arquivos que o projeto cita por caminho relativo: malhas, desenhos e varredura 3D."""
    names = []
    for body in doc.get("robot", {}).get("bodies") or []:
        geometry = body.get("geometry") or {}
        if geometry.get("shape") == "mesh":
            names.append(geometry.get("file"))
        names.append((body.get("visual") or {}).get("file"))
    names.append((doc.get("scenario", {}).get("world") or {}).get("file"))
    return sorted({n for n in names if isinstance(n, str) and n})


class ProjectStore:
    """As pastas abertas nesta sessao. `folders` e o mapa nome -> pasta que o servidor
    consulta para resolver caminhos relativos (server/app.create_app)."""

    def __init__(self, workspace: Path, state: Path | None = None) -> None:
        self.workspace = Path(workspace)
        self.state = Path(state) if state is not None else state_dir()
        self.folders: dict[str, Path] = {}
        self._files: dict[str, dict[str, str]] = {}
        self._seen: dict[str, dict[str, str | None]] = {}
        self._draft_is_ours = False

    # ------------------------------------------------------------------ abrir

    def _name_for(self, folder: Path) -> str:
        for name, known in self.folders.items():
            if known == folder:
                return name
        base = re.sub(r"[^\w-]+", "-", folder.name).strip("-") or "projeto"
        name, n = base, 2
        while name in self.folders or (self.workspace / name).is_dir():
            name, n = f"{base}-{n}", n + 1
        return name

    def _register(self, folder: Path) -> str:
        files = {"robot": ROBOT, "scenario": scenario_name(folder), "mission": MISSION}
        name = self._name_for(folder)
        self.folders[name] = folder
        self._files[name] = files
        self._seen[name] = {f: _digest(folder / f) for f in files.values()}
        return name

    def open(self, folder: str | Path) -> str:
        folder = Path(folder).resolve()
        if not (folder / ROBOT).is_file():
            raise ProjectError(f"'{folder.name}' não é um projeto da bancada: falta o {ROBOT}")
        name = self._register(folder)
        self._remember(folder)
        return name

    def folder_of(self, name: str | None) -> Path | None:
        """Pasta gravavel do projeto; exemplo aberto nao tem, e e salvo como copia."""
        return self.folders.get(name) if name else None

    # ----------------------------------------------------------------- salvar

    def save(self, name: str, doc: dict, *, force: bool = False) -> list[str]:
        """Grava o que mudou e devolve os nomes dos arquivos regravados."""
        folder = self.folder_of(name)
        if folder is None:
            raise ProjectError("este projeto ainda não tem pasta; use Salvar como")
        if not folder.is_dir():
            raise ProjectError(f"a pasta '{folder}' não existe mais; use Salvar como")
        files, seen = self._files[name], self._seen[name]
        changed = [f for f in files.values() if _digest(folder / f) != seen[f]]
        if changed and not force:
            raise ProjectConflict(
                f"{', '.join(changed)} mudou no disco depois que o projeto foi aberto"
            )
        written = []
        for key, filename in files.items():
            path, content = folder / filename, _plain(doc[key])
            if path.is_file() and _load(path) == content:
                seen[filename] = _digest(path)
                continue
            if path.is_file():
                shutil.copyfile(path, path.with_name(f"{filename}.bak"))
            write_atomic(
                path,
                yaml.safe_dump(content, sort_keys=False, allow_unicode=True, width=EXPORT_WIDTH),
            )
            seen[filename] = _digest(path)
            written.append(filename)
        self._remember(folder)
        self.clear_draft()
        return written

    def save_as(self, folder: str | Path, doc: dict, source: str | None = None) -> str:
        """Projeto novo numa pasta nova ou vazia, com os arquivos que ele cita."""
        folder = Path(folder).resolve()
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise ProjectError(f"já existe '{folder.name}' nesse lugar e não está vazio")
        base = self._base_of(source)
        copies = []
        for relative in linked_files(doc):
            path = Path(relative)
            if path.is_absolute() or path.drive or path.root or ".." in path.parts:
                raise ProjectError(f"o caminho '{relative}' tem que ser relativo ao projeto")
            if base is None or not (base / path).is_file():
                raise ProjectError(f"não achei o arquivo '{relative}' citado pelo projeto")
            copies.append((base / path, folder / path))
        folder.mkdir(parents=True, exist_ok=True)
        for origin, target in copies:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)
        name = self._register(folder)
        if source is not None and source not in self.folders:
            example = self.workspace / source
            if example.is_dir():
                self._files[name]["scenario"] = scenario_name(example)
                self._seen[name][self._files[name]["scenario"]] = None
        self.save(name, doc)
        return name

    def _base_of(self, source: str | None) -> Path | None:
        if source is None:
            return None
        return self.folders.get(source, self.workspace / source)

    # --------------------------------------------------- recentes e rascunho

    def _read_state(self, filename: str):
        try:
            return json.loads((self.state / filename).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # nunca gravado, ou estragado: recomeca vazio

    def _write_state(self, filename: str, value) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        write_atomic(self.state / filename, json.dumps(value, ensure_ascii=False))

    def _remember(self, folder: Path) -> None:
        others = [p for p in self._recent_paths() if p != str(folder)]
        self._write_state("recentes.json", [str(folder), *others][:MAX_RECENTS])

    def _recent_paths(self) -> list[str]:
        saved = self._read_state("recentes.json")
        return [p for p in saved if isinstance(p, str)] if isinstance(saved, list) else []

    def recents(self) -> list[dict]:
        """So os que ainda existem: uma pasta apagada some da lista."""
        paths = [Path(p) for p in self._recent_paths()]
        return [{"name": p.name, "path": str(p)} for p in paths if (p / ROBOT).is_file()]

    def open_recent(self, path: str) -> str:
        """A pagina so reabre por aqui o que ja esta na lista, nunca um caminho qualquer."""
        if path not in self._recent_paths():
            raise ProjectError("esse projeto não está na lista de recentes")
        return self.open(path)

    def keep_draft(self, name: str | None, doc: dict) -> None:
        old = self.state / "rascunho.json"
        if not self._draft_is_ours and old.is_file():
            # Rascunho de outra vez que ninguem recuperou nem descartou: nao se perde.
            os.replace(old, self.state / "rascunho-anterior.json")
        self._draft_is_ours = True
        folder = self.folder_of(name)
        self._write_state(
            "rascunho.json",
            {
                "project": name if folder is None else None,  # nome de exemplo
                "folder": str(folder) if folder is not None else None,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
                "doc": doc,
            },
        )

    def draft(self) -> dict | None:
        saved = self._read_state("rascunho.json")
        if not isinstance(saved, dict) or not isinstance(saved.get("doc"), dict):
            return None
        robot = saved["doc"].get("robot") or {}
        return {"robot": robot.get("name", ""), "saved_at": saved.get("saved_at", "")}

    def recover_draft(self) -> dict:
        saved = self._read_state("rascunho.json")
        if self.draft() is None:
            raise ProjectError("não há rascunho para recuperar")
        name, folder = saved.get("project"), saved.get("folder")
        if folder and (Path(folder) / ROBOT).is_file():
            name = self._register(Path(folder))
        elif name and not (self.workspace / name).is_dir():
            name = None
        self._draft_is_ours = True
        return {"doc": saved["doc"], "project": name}

    def clear_draft(self) -> None:
        (self.state / "rascunho.json").unlink(missing_ok=True)
