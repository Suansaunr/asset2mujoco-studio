"""DAG graph model, Kahn topological sort, level grouping, and cycle detection."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any


class CycleDetectedError(ValueError):
    """Raised when a workflow graph contains a directed cycle."""

    def __init__(self, cycle_nodes: list[str]) -> None:
        self.cycle_nodes = sorted(cycle_nodes)
        super().__init__(f"检测到有向环（循环依赖），无法调度执行: {', '.join(self.cycle_nodes)}")


@dataclass
class NodeSpec:
    id: str
    type: str
    x: float = 0.0
    y: float = 0.0
    width: float = 300.0
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class EdgeSpec:
    from_node: str
    from_port: str
    to_node: str
    to_port: str
    dtype: str = ""


class DAGGraph:
    """Directed Acyclic Graph built from the frontend infinite-canvas graph.json."""

    def __init__(self, nodes: dict[str, NodeSpec], edges: list[EdgeSpec]) -> None:
        self.nodes = nodes
        self.edges = [
            e for e in edges if e.from_node in nodes and e.to_node in nodes
        ]
        self.outgoing: dict[str, list[EdgeSpec]] = defaultdict(list)
        self.incoming: dict[str, list[EdgeSpec]] = defaultdict(list)
        for e in self.edges:
            self.outgoing[e.from_node].append(e)
            self.incoming[e.to_node].append(e)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DAGGraph":
        nodes: dict[str, NodeSpec] = {}
        for n in raw.get("nodes") or []:
            nid = str(n.get("id", "")).strip()
            if not nid:
                continue
            nodes[nid] = NodeSpec(
                id=nid,
                type=str(n.get("type", "")),
                x=float(n.get("x", 0.0) or 0.0),
                y=float(n.get("y", 0.0) or 0.0),
                width=float(n.get("width", 300.0) or 300.0),
                data=dict(n.get("data") or {}),
            )
        edges: list[EdgeSpec] = []
        for e in raw.get("edges") or []:
            edges.append(
                EdgeSpec(
                    from_node=str(e.get("fromNode") or e.get("from_node") or ""),
                    from_port=str(e.get("fromPort") or e.get("from_port") or ""),
                    to_node=str(e.get("toNode") or e.get("to_node") or ""),
                    to_port=str(e.get("toPort") or e.get("to_port") or ""),
                    dtype=str(e.get("dtype") or ""),
                )
            )
        return cls(nodes, edges)

    def parents(self, node_id: str, port: str | None = None) -> list[str]:
        out: list[str] = []
        for e in self.incoming.get(node_id, []):
            if port is not None and e.to_port != port:
                continue
            if e.from_node not in out:
                out.append(e.from_node)
        return out

    def children(self, node_id: str) -> list[str]:
        out: list[str] = []
        for e in self.outgoing.get(node_id, []):
            if e.to_node not in out:
                out.append(e.to_node)
        return out

    def ancestors_of(self, target_ids: list[str]) -> set[str]:
        """Return target_ids plus all transitive upstream dependency node IDs."""
        visited: set[str] = set()
        queue = deque(nid for nid in target_ids if nid in self.nodes)
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for p in self.parents(cur):
                if p not in visited:
                    queue.append(p)
        return visited

    def descendants_of(self, source_ids: list[str]) -> set[str]:
        """Return source_ids plus all transitive downstream node IDs (for dirty propagation)."""
        visited: set[str] = set()
        queue = deque(nid for nid in source_ids if nid in self.nodes)
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for c in self.children(cur):
                if c not in visited:
                    queue.append(c)
        return visited

    def topological_levels(self, subset: set[str] | None = None) -> list[list[str]]:
        """Kahn's algorithm returning parallelizable execution waves (levels).

        Raises CycleDetectedError if any cycle exists within the active subgraph.
        """
        active = set(self.nodes.keys()) if subset is None else (subset & set(self.nodes.keys()))
        in_degree: dict[str, int] = {nid: 0 for nid in active}
        adj: dict[str, set[str]] = {nid: set() for nid in active}

        for e in self.edges:
            if e.from_node in active and e.to_node in active:
                if e.to_node not in adj[e.from_node]:
                    adj[e.from_node].add(e.to_node)
                    in_degree[e.to_node] += 1

        ready = sorted(nid for nid, deg in in_degree.items() if deg == 0)
        levels: list[list[str]] = []
        visited = 0

        while ready:
            levels.append(ready)
            visited += len(ready)
            next_ready: list[str] = []
            for u in ready:
                for v in adj[u]:
                    in_degree[v] -= 1
                    if in_degree[v] == 0:
                        next_ready.append(v)
            ready = sorted(next_ready)

        if visited != len(active):
            cycle_nodes = [nid for nid, deg in in_degree.items() if deg > 0]
            raise CycleDetectedError(cycle_nodes)

        return levels

    def topological_order(self, subset: set[str] | None = None) -> list[str]:
        return [nid for level in self.topological_levels(subset) for nid in level]
