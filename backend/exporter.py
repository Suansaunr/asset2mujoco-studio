"""Dual-side exporter for single-object OR multi-object MuJoCo scene bundles."""
from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from .config import (
    DEFAULT_WIN_EXPORT_ROOT,
    DEFAULT_WSL_DISTRO,
    DEFAULT_WSL_EXPORT_ROOT,
    DEFAULT_WSL_PYTHON,
    win_to_wsl_path,
)


def export_to_windows(bundle_name: str, mujoco_dir: Path, target_root: str | None = None) -> dict:
    root = Path(target_root) if target_root else DEFAULT_WIN_EXPORT_ROOT
    dest = root / bundle_name
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(mujoco_dir, dest)
    return {
        "target": "windows",
        "ok": True,
        "path": str(dest),
        "model_xml": str(dest / "model.xml"),
    }


def export_to_wsl(bundle_name: str, mujoco_dir: Path, target_root: str | None = None, verify: bool = True) -> dict:
    wsl_src = win_to_wsl_path(mujoco_dir)
    wsl_root = (target_root or DEFAULT_WSL_EXPORT_ROOT).rstrip("/")
    dest_expr = f"{wsl_root}/{bundle_name}"
    if dest_expr.startswith("~/"):
        dest_expr = f"$HOME/{dest_expr[2:]}"

    cmd_parts = [
        "set -e",
        f'DEST="{dest_expr}"',
        'rm -rf "$DEST"',
        'mkdir -p "$DEST"',
        f'cp -r "{wsl_src}/." "$DEST/"',
        'sed -i "s/\\r$//" "$DEST/model.xml"',
        'if [ -f "$DEST/scene.xml" ]; then sed -i "s/\\r$//" "$DEST/scene.xml"; fi',
        'echo "EXPORTED_TO:$DEST"',
    ]
    if verify:
        cmd_parts.append(
            f'{DEFAULT_WSL_PYTHON} -c "import mujoco, os; p=os.path.expandvars(\\"$DEST/model.xml\\"); '
            f'm=mujoco.MjModel.from_xml_path(p); print(\\"WSL_VERIFY_OK:nbody=\\"+str(m.nbody)+\\",ngeom=\\"+str(m.ngeom))"'
        )

    res = subprocess.run(
        ["wsl", "-d", DEFAULT_WSL_DISTRO, "--", "bash", "-lc", "\n".join(cmd_parts)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    ok = res.returncode == 0
    resolved_dest = ""
    verify_line = ""
    for line in res.stdout.splitlines():
        if line.startswith("EXPORTED_TO:"):
            resolved_dest = line.split(":", 1)[1].strip()
        if line.startswith("WSL_VERIFY_OK:"):
            verify_line = line.strip()

    return {
        "target": "wsl2",
        "ok": ok,
        "path": resolved_dest or f"{wsl_root}/{bundle_name}",
        "verified": bool(verify_line),
        "verify_detail": verify_line or res.stderr.strip()[-300:],
    }


def build_zip_bundle(bundle_name: str, mujoco_dir: Path) -> Path:
    zip_path = mujoco_dir.parent / f"{bundle_name}_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in mujoco_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(mujoco_dir).as_posix())
    return zip_path
