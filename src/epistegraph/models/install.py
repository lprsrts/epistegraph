"""Install the programs that run or read beside Epistegraph: llama.cpp and Docling."""

import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path

from .. import config, system
from . import download, local
from .download import File

_BUILD = "b13697"  # of llama.cpp
_LLAMA = f"https://github.com/ggml-org/llama.cpp/releases/download/{_BUILD}/llama-{_BUILD}-bin-"
_DOCLING = "2.159.1"
_DOCUMENTS = (
    "format-web,format-office,format-email,format-iwork,format-opendocument,format-xml-jats"
)
_READERS = ["layout", "tableformer", "code_formula"]  # Docling's models that are used


def _build(name: str, size: int, sha: str) -> File:
    return File(_LLAMA + name, size, sha)


# Those for Linux and Windows use the graphics card through Vulkan, and the processor without one.
_BUILDS = {
    ("darwin", "arm64"): _build(
        "macos-arm64.tar.gz",
        17911799,
        "9454275f65199bebbd4af35879bdbc00ca225a05da72d6cc6838f3bda0799138",
    ),
    ("linux", "x86_64"): _build(
        "ubuntu-vulkan-x64.tar.gz",
        29510640,
        "af96d4b56f5c65a5f3e124b66d98dce8116aa9a200f170b2be988562492a1aae",
    ),
    ("linux", "aarch64"): _build(
        "ubuntu-vulkan-arm64.tar.gz",
        24947350,
        "657399f968041354846bc624f1075a3780102567f10f37cf40ae7eb75279519f",
    ),
    ("win32", "amd64"): _build(
        "win-vulkan-x64.zip",
        31177513,
        "a9dc42b4b3ba8ab09aea4ba6787bf57ff9f127c996df0d842b00599da690276f",
    ),
    ("win32", "arm64"): _build(
        "win-vulkan-arm64.zip",
        20333037,
        "b509a0f4f601b928c360f9a0a1470df7d65e0060a441ea0e5bb61594cd90d294",
    ),
}


def llama(settings: config.Settings, say: Callable[[str], None]) -> None:
    """Put llama.cpp into the home folder, unless it is on this computer. Raises RuntimeError.

    It is started once, so that a missing library is known before a model is downloaded.
    """
    if not local.program(settings):
        _llama(settings, say)
    local.check(settings)


def _llama(settings: config.Settings, say: Callable[[str], None]) -> None:
    kind = sys.platform, platform.machine().lower()
    if kind not in _BUILDS:
        raise RuntimeError(
            f"there is no build of llama.cpp for {' '.join(kind)}. Install it yourself, as "
            "https://github.com/ggml-org/llama.cpp says"
        )
    file, folder = _BUILDS[kind], settings.llama
    archive = folder.with_name(file.name)
    download.get(file, archive, say)
    new = folder.with_name("llama.new")
    if new.exists():
        shutil.rmtree(new)
    if file.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as packed:
            packed.extractall(new)
    else:
        with tarfile.open(archive) as packed:
            packed.extractall(new, filter="data")
    if folder.exists():
        shutil.rmtree(folder)
    new.replace(folder)
    archive.unlink()
    if not local.program(settings):
        raise RuntimeError(f"llama.cpp was unpacked, but its server is not in {folder}")
    say("llama.cpp is installed")


def _torch() -> str:
    """The version of PyTorch to install, as uv names it. On a Mac there is only one.

    With "auto" it fits the graphics card. The one for the processor is far smaller.
    """
    if system.graphics_are_full() or system.graphics_are_out_of_reach():
        return "cpu"
    return "auto"


def docling_gb() -> int:
    """About how many GB Docling takes with the part for PDF files."""
    if system.MAC:
        return 2
    return 8 if _torch() == "auto" and shutil.which("nvidia-smi") else 3


def docling_size() -> str:
    return f"about {docling_gb()} GB"


def docling(
    settings: config.Settings, say: Callable[[str], None], *, only_documents: bool = False
) -> None:
    """Install Docling in an environment of its own, with its models. Raises RuntimeError.

    A stopped call is done again, and what was downloaded is used. With `only_documents` it cannot
    read PDF files and pictures, and needs no models.
    """
    venv = settings.home / "docling" / "venv"
    python = system.python_of(venv)
    if settings.reader != python:
        raise RuntimeError(f"the setting `reader` names another Python, {settings.reader}")
    if only_documents:
        say("installing Docling without the part for PDF files, about 200 MB")
        _install(venv, python, [f"docling-slim[{_DOCUMENTS}]=={_DOCLING}"])
        say("Docling is installed, so Office files, web pages, books and wikis can be read")
        return
    packages = [f"docling=={_DOCLING}", f"docling-slim[format-opendocument]=={_DOCLING}"]
    scans = []
    if not system.MAC:  # macOS reads scans itself
        packages.append("onnxruntime")
        scans.append("rapidocr")
    say(f"installing Docling, {docling_size()} with its models")
    _install(venv, python, packages)
    say("getting its models")
    tools = python.with_name("docling-tools.exe" if system.WINDOWS else "docling-tools")
    _run([str(tools), "models", "download", "-o", str(settings.models), *_READERS, *scans])
    say("Docling is installed, so PDF and Office files can be read")


def _install(venv: Path, python: Path, packages: list[str]) -> None:
    if uv := shutil.which("uv"):
        _run([uv, "venv", "--allow-existing", "--python", "3.13", str(venv)])
        for_python = ["--torch-backend", _torch(), "--python", str(python)]
        _run([uv, "pip", "install", *for_python, *packages])
    else:
        _run([sys.executable, "-m", "venv", str(venv)])
        _run([str(python), "-m", "pip", "install", *packages])


def lacks_docling(settings: config.Settings) -> str:
    """Say what is missing to read PDF files, "" for nothing."""
    if not settings.reader.is_file():
        return "not installed"
    names = ["docling-project--docling-layout-heron", "docling-project--docling-models"]
    if not all((settings.models / name).is_dir() for name in names):
        return "its models are missing"
    return ""


def _run(command: list[str]) -> None:
    if subprocess.run(command, stdin=subprocess.DEVNULL).returncode:
        raise RuntimeError(f"`{Path(command[0]).name} {command[1]}` did not work")
