"""Environment & external toolchain configuration (loaded from optional .env file)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
WORKSPACE_DIR = PROJECT_ROOT / "workspace"
INBOX_DIR = WORKSPACE_DIR / "inbox"
JOBS_DIR = WORKSPACE_DIR / "jobs"


def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_WIN_EXPORT_ROOT = Path(
    os.environ.get("STUDIO_WIN_EXPORT_ROOT") or str(WORKSPACE_DIR / "exports")
)
DEFAULT_WSL_DISTRO = os.environ.get("STUDIO_WSL_DISTRO", "Ubuntu-24.04").strip()
DEFAULT_WSL_PYTHON = os.environ.get("STUDIO_WSL_MUJOCO_PYTHON", "").strip()
DEFAULT_WSL_EXPORT_ROOT = os.environ.get("STUDIO_WSL_EXPORT_ROOT", "~/mujoco_assets").strip()

_win_mj_env = os.environ.get("STUDIO_WIN_MUJOCO_PYTHON", "").strip()
WIN_MUJOCO_PYTHON = Path(_win_mj_env) if _win_mj_env else Path(sys.executable)


def detect_blender() -> str | None:
    env_path = os.environ.get("STUDIO_BLENDER_PATH", "").strip()
    if env_path and Path(env_path).exists():
        return env_path
    found = shutil.which("blender")
    if found:
        return found
    # Common default install roots on Windows / macOS / Linux
    for root in (Path(r"C:\Program Files\Blender Foundation"),):
        if root.exists():
            matches = sorted(root.glob("Blender*/blender.exe"), reverse=True)
            if matches:
                return str(matches[0])
    return None


def win_to_wsl_path(path: Path | str) -> str:
    p = Path(path).resolve()
    drive = p.drive.rstrip(":").lower()
    rest = p.as_posix().split(":", 1)[1] if ":" in p.as_posix() else p.as_posix()
    return f"/mnt/{drive}{rest}"


def check_coacd_available() -> bool:
    try:
        import coacd  # noqa: F401
        return True
    except Exception:
        return False


def check_win_mujoco_available() -> bool:
    if not WIN_MUJOCO_PYTHON.exists():
        return False
    try:
        res = subprocess.run(
            [str(WIN_MUJOCO_PYTHON), "-c", "import mujoco"],
            capture_output=True,
            timeout=6,
        )
        return res.returncode == 0
    except Exception:
        return False


def check_wsl_available() -> bool:
    if not DEFAULT_WSL_DISTRO or not DEFAULT_WSL_PYTHON:
        return False
    try:
        res = subprocess.run(
            ["wsl", "-d", DEFAULT_WSL_DISTRO, "--", "test", "-x", DEFAULT_WSL_PYTHON],
            capture_output=True,
            timeout=15,
        )
        return res.returncode == 0
    except Exception:
        return False


def get_environment_status() -> dict:
    blender_path = detect_blender()
    return {
        "project_root": str(PROJECT_ROOT),
        "blender_path": blender_path,
        "blender_available": blender_path is not None,
        "coacd_available": check_coacd_available(),
        "win_mujoco_python": str(WIN_MUJOCO_PYTHON) if WIN_MUJOCO_PYTHON.exists() else None,
        "win_mujoco_available": check_win_mujoco_available(),
        "wsl_distro": DEFAULT_WSL_DISTRO,
        "wsl_mujoco_python": DEFAULT_WSL_PYTHON,
        "wsl_available": check_wsl_available(),
        "default_win_export_root": str(DEFAULT_WIN_EXPORT_ROOT),
        "default_wsl_export_root": DEFAULT_WSL_EXPORT_ROOT,
    }
