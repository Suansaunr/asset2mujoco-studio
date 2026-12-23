"""Per-node isolated artifact store for true DAG multi-object workflows."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import INBOX_DIR, JOBS_DIR


def sanitize(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_").lower()
    return slug[:40] or "item"


class ProjectStore:
    def __init__(self, jobs_dir: Path = JOBS_DIR) -> None:
        self.jobs_dir = jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        INBOX_DIR.mkdir(parents=True, exist_ok=True)

    def project_dir(self, job_id: str) -> Path:
        return self.jobs_dir / sanitize(job_id)

    def node_dir(self, job_id: str, node_id: str) -> Path:
        d = self.project_dir(job_id) / "nodes" / sanitize(node_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def create_project(self, name: str = "Multi-Object Scene") -> dict[str, Any]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"{sanitize(name)}_{ts}"
        root = self.project_dir(job_id)
        (root / "nodes").mkdir(parents=True, exist_ok=True)
        now = datetime.now().isoformat(timespec="seconds")
        meta = {
            "job_id": job_id,
            "name": name,
            "version": 2,
            "created_at": now,
            "updated_at": now,
        }
        self.save_meta(job_id, meta)
        return meta

    def list_projects(self) -> list[dict[str, Any]]:
        out = []
        for child in sorted(self.jobs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if child.is_dir() and (child / "meta.json").exists():
                try:
                    m = json.loads((child / "meta.json").read_text(encoding="utf-8"))
                    out.append({
                        "job_id": m.get("job_id", child.name),
                        "name": m.get("name", child.name),
                        "version": m.get("version", 1),
                        "updated_at": m.get("updated_at"),
                    })
                except Exception:
                    pass
        return out

    def load_meta(self, job_id: str) -> dict[str, Any]:
        p = self.project_dir(job_id) / "meta.json"
        if not p.exists():
            raise FileNotFoundError(f"Project not found: {job_id}")
        return json.loads(p.read_text(encoding="utf-8"))

    def save_meta(self, job_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        meta["updated_at"] = datetime.now().isoformat(timespec="seconds")
        p = self.project_dir(job_id) / "meta.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta

    def load_node_state(self, job_id: str, node_id: str) -> dict[str, Any]:
        p = self.node_dir(job_id, node_id) / "state.json"
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save_node_state(self, job_id: str, node_id: str, state: dict[str, Any]) -> dict[str, Any]:
        state["node_id"] = sanitize(node_id)
        state["updated_at"] = datetime.now().isoformat(timespec="seconds")
        p = self.node_dir(job_id, node_id) / "state.json"
        p.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        return state

    def load_graph(self, job_id: str) -> dict[str, Any] | None:
        p = self.project_dir(job_id) / "graph.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def save_graph(self, job_id: str, graph: dict[str, Any]) -> None:
        p = self.project_dir(job_id) / "graph.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")

    def file_url(self, job_id: str, abs_path: Path) -> str:
        rel = abs_path.relative_to(self.project_dir(job_id)).as_posix()
        return f"/jobs-files/{sanitize(job_id)}/{rel}"

    def get_project_snapshot(self, job_id: str) -> dict[str, Any]:
        meta = self.load_meta(job_id)
        nodes_root = self.project_dir(job_id) / "nodes"
        nodes_state: dict[str, Any] = {}
        if nodes_root.exists():
            for nd in sorted(nodes_root.iterdir()):
                if nd.is_dir():
                    st = self.load_node_state(job_id, nd.name)
                    if st:
                        nodes_state[nd.name] = st
        return {
            "meta": meta,
            "graph": self.load_graph(job_id),
            "nodes": nodes_state,
        }
