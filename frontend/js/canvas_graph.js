/**
 * Blender Geometry Nodes-style Infinite Canvas Graph Engine (v2).
 * Supports multi-input sockets (like Blender Join Geometry), on-demand renderer notifications,
 * edge change callbacks (for true live DAG disconnection/reconnection), and minimap.
 */

const SOCKET_COLORS = {
  prompt: "#E278B8",
  image: "#D4C92B",
  mesh: "#00D6A3",
  asset: "#E87D0D",
  mjcf: "#63C763",
};

const NODE_MINIMAP_COLORS = {
  prompt_opt: "#8c488c",
  image_gen: "#a69022",
  tripo_mesh: "#3575b0",
  blender_process: "#cf6c14",
  mujoco_sim: "#348a53",
  dual_export: "#5c636f",
};

const SVG_OFFSET = 4000;

export class InfiniteNodeGraph {
  constructor(canvasLayerEl, worldEl, edgeSvgEl, nodesContainerEl, minimapCanvasEl, callbacks = {}) {
    this.layerEl = canvasLayerEl;
    this.worldEl = worldEl;
    this.edgeSvgEl = edgeSvgEl;
    this.nodesEl = nodesContainerEl;
    this.minimapCanvas = minimapCanvasEl;
    this.minimapCtx = minimapCanvasEl.getContext("2d");
    this.cb = callbacks;

    this.tx = 30;
    this.ty = 40;
    this.zoom = 0.78;
    this.minZoom = 0.25;
    this.maxZoom = 1.75;

    this.nodes = new Map();
    this.edges = [];
    this.activeEdgeIds = new Set();
    this.selectedNodeId = null;
    this.topZ = 15;
    this.wiring = null;
    this.spaceHeld = false;

    this._bindCanvasEvents();
    this._applyTransform();
  }

  _bindCanvasEvents() {
    let panning = false;
    let panStartX = 0, panStartY = 0, startTx = 0, startTy = 0;

    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) {
        this.spaceHeld = true;
      }
    });
    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") this.spaceHeld = false;
    });

    this.layerEl.addEventListener("pointerdown", (e) => {
      const isBg = e.target === this.layerEl || e.target === this.worldEl || e.target === this.edgeSvgEl;
      if (e.button === 1 || (e.button === 0 && (isBg || this.spaceHeld))) {
        e.preventDefault();
        panning = true;
        panStartX = e.clientX;
        panStartY = e.clientY;
        startTx = this.tx;
        startTy = this.ty;
        this.layerEl.classList.add("panning");
        this.layerEl.setPointerCapture(e.pointerId);
        if (isBg) this.selectNode(null);
      }
    });

    this.layerEl.addEventListener("pointermove", (e) => {
      if (panning) {
        this.tx = startTx + (e.clientX - panStartX);
        this.ty = startTy + (e.clientY - panStartY);
        this._applyTransform();
      }
      if (this.wiring) {
        const pt = this.screenToWorld(e.clientX, e.clientY);
        this._updateTempWire(pt.x, pt.y);
      }
    });

    const endPan = (e) => {
      if (panning) {
        panning = false;
        this.layerEl.classList.remove("panning");
        try { this.layerEl.releasePointerCapture(e.pointerId); } catch {}
        this.cb.onGraphChanged?.();
      }
      if (this.wiring) {
        this.wiring.tempPath?.remove();
        this.wiring = null;
      }
    };
    this.layerEl.addEventListener("pointerup", endPan);
    window.addEventListener("pointerup", () => {
      if (this.wiring) {
        this.wiring.tempPath?.remove();
        this.wiring = null;
      }
    });

    this.layerEl.addEventListener("wheel", (e) => {
      if (e.target.closest("textarea, select, .obj-table, .scene-items-list")) return;
      if (e.altKey && e.target.closest(".node-3d-slot")) return;
      e.preventDefault();
      const rect = this.layerEl.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.09 : 0.915;
      const nextZoom = Math.max(this.minZoom, Math.min(this.maxZoom, this.zoom * factor));
      const sc = nextZoom / this.zoom;
      this.tx = mx - (mx - this.tx) * sc;
      this.ty = my - (my - this.ty) * sc;
      this.zoom = nextZoom;
      this._applyTransform();
    }, { passive: false });

    this.minimapCanvas.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      const r = this.minimapCanvas.getBoundingClientRect();
      if (!this._mmBounds) return;
      const { minX, minY, scale, padX, padY } = this._mmBounds;
      const wx = minX + (e.clientX - r.left - padX) / scale;
      const wy = minY + (e.clientY - r.top - padY) / scale;
      const lr = this.layerEl.getBoundingClientRect();
      this.tx = lr.width * 0.5 - wx * this.zoom;
      this.ty = lr.height * 0.5 - wy * this.zoom;
      this._applyTransform();
    });
  }

  screenToWorld(clientX, clientY) {
    const rect = this.layerEl.getBoundingClientRect();
    return {
      x: (clientX - rect.left - this.tx) / this.zoom,
      y: (clientY - rect.top - this.ty) / this.zoom,
    };
  }

  _applyTransform() {
    this.worldEl.style.transform = `translate(${this.tx}px, ${this.ty}px) scale(${this.zoom})`;
    const major = 120 * this.zoom;
    const minor = 24 * this.zoom;
    this.layerEl.style.backgroundSize = `${major}px ${major}px, ${minor}px ${minor}px`;
    this.layerEl.style.backgroundPosition = `${this.tx}px ${this.ty}px, ${this.tx}px ${this.ty}px`;
    this.drawMinimap();
    this.cb.onTransform?.();
  }

  selectNode(nodeId) {
    this.selectedNodeId = nodeId;
    for (const [id, n] of this.nodes) {
      n.el.classList.toggle("selected", id === nodeId);
      if (id === nodeId) {
        this.topZ += 1;
        n.el.style.zIndex = String(this.topZ);
      }
    }
    this.cb.onNodeSelected?.(nodeId);
  }

  getIncoming(nodeId, port = null) {
    return this.edges.filter((e) => e.toNode === nodeId && (port === null || e.toPort === port));
  }

  getOutgoing(nodeId, port = null) {
    return this.edges.filter((e) => e.fromNode === nodeId && (port === null || e.fromPort === port));
  }

  registerNode(nodeSpec, el) {
    const node = {
      id: nodeSpec.id,
      type: nodeSpec.type,
      x: nodeSpec.x ?? 100,
      y: nodeSpec.y ?? 100,
      width: nodeSpec.width ?? 290,
      collapsed: !!nodeSpec.collapsed,
      data: nodeSpec.data || {},
      el,
    };
    el.style.left = `${node.x}px`;
    el.style.top = `${node.y}px`;
    el.style.width = `${node.width}px`;
    if (node.collapsed) el.classList.add("collapsed");

    el.addEventListener("pointerdown", () => this.selectNode(node.id));

    const hdr = el.querySelector(".node-header");
    let dragging = false;
    let sx = 0, sy = 0, ox = 0, oy = 0;

    hdr.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button") || e.button !== 0 || this.spaceHeld) return;
      e.stopPropagation();
      this.selectNode(node.id);
      dragging = true;
      document.body.classList.add("dragging-node");
      sx = e.clientX; sy = e.clientY;
      ox = node.x; oy = node.y;
      hdr.setPointerCapture(e.pointerId);
    });

    hdr.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      node.x = Math.round(ox + (e.clientX - sx) / this.zoom);
      node.y = Math.round(oy + (e.clientY - sy) / this.zoom);
      el.style.left = `${node.x}px`;
      el.style.top = `${node.y}px`;
      this.redrawEdges();
      this.drawMinimap();
      this.cb.onTransform?.();
    });

    hdr.addEventListener("pointerup", (e) => {
      if (!dragging) return;
      dragging = false;
      document.body.classList.remove("dragging-node");
      try { hdr.releasePointerCapture(e.pointerId); } catch {}
      this.cb.onGraphChanged?.();
    });

    el.querySelectorAll(".socket-dot.out").forEach((dot) => {
      dot.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        e.preventDefault();
        const fromPort = dot.dataset.port;
        const dtype = dot.dataset.dtype;
        const tempPath = document.createElementNS("http://www.w3.org/2000/svg", "path");
        tempPath.setAttribute("fill", "none");
        tempPath.setAttribute("stroke", SOCKET_COLORS[dtype] || "#fff");
        tempPath.setAttribute("stroke-width", "2.6");
        tempPath.setAttribute("stroke-dasharray", "5 5");
        this.edgeSvgEl.appendChild(tempPath);
        this.wiring = { fromNode: node.id, fromPort, dtype, tempPath };
        const pt = this.screenToWorld(e.clientX, e.clientY);
        this._updateTempWire(pt.x, pt.y);
      });
    });

    el.querySelectorAll(".socket-dot.in").forEach((dot) => {
      dot.addEventListener("pointerup", (e) => {
        if (!this.wiring) return;
        e.stopPropagation();
        const toPort = dot.dataset.port;
        const dtype = dot.dataset.dtype;
        if (this.wiring.fromNode !== node.id && this.wiring.dtype === dtype) {
          this.addEdge(this.wiring.fromNode, this.wiring.fromPort, node.id, toPort, dtype, true);
        }
        this.wiring.tempPath?.remove();
        this.wiring = null;
      });
      dot.addEventListener("dblclick", (e) => {
        e.stopPropagation();
        const toPort = dot.dataset.port;
        const removed = this.edges.filter((ed) => ed.toNode === node.id && ed.toPort === toPort);
        this.edges = this.edges.filter((ed) => !(ed.toNode === node.id && ed.toPort === toPort));
        this.redrawEdges();
        if (removed.length) {
          this.cb.onEdgesChanged?.(node.id);
          this.cb.onGraphChanged?.();
        }
      });
    });

    this.nodesEl.appendChild(el);
    this.nodes.set(node.id, node);
    this.redrawEdges();
    this.drawMinimap();
    this.cb.onTransform?.();
    return node;
  }

  removeNode(nodeId) {
    const node = this.nodes.get(nodeId);
    if (!node) return;
    const affectedTargets = new Set(this.edges.filter((e) => e.fromNode === nodeId).map((e) => e.toNode));
    node.el.remove();
    this.nodes.delete(nodeId);
    this.edges = this.edges.filter((e) => e.fromNode !== nodeId && e.toNode !== nodeId);
    if (this.selectedNodeId === nodeId) this.selectedNodeId = null;
    this.redrawEdges();
    this.drawMinimap();
    this.cb.onNodeRemoved?.(nodeId);
    for (const tid of affectedTargets) this.cb.onEdgesChanged?.(tid);
    this.cb.onGraphChanged?.();
    this.cb.onTransform?.();
  }

  addEdge(fromNode, fromPort, toNode, toPort, dtype, notify = false) {
    const targetNode = this.nodes.get(toNode);
    const isMulti = targetNode?.el.querySelector(`.socket-dot.in[data-port="${toPort}"]`)?.classList.contains("multi");
    if (!isMulti) {
      this.edges = this.edges.filter((e) => !(e.toNode === toNode && e.toPort === toPort));
    }
    const exists = this.edges.some(
      (e) => e.fromNode === fromNode && e.fromPort === fromPort && e.toNode === toNode && e.toPort === toPort
    );
    if (!exists) {
      this.edges.push({
        id: `${fromNode}:${fromPort}->${toNode}:${toPort}`,
        fromNode, fromPort, toNode, toPort, dtype,
      });
    }
    this.redrawEdges();
    if (notify) {
      this.cb.onEdgesChanged?.(toNode);
      this.cb.onGraphChanged?.();
    }
  }

  setNodeFlowActive(nodeId, active) {
    for (const e of this.edges) {
      if (e.fromNode === nodeId || e.toNode === nodeId) {
        if (active) this.activeEdgeIds.add(e.id);
        else this.activeEdgeIds.delete(e.id);
      }
    }
    this.redrawEdges();
  }

  _getSocketWorldPos(nodeId, direction, portName) {
    const node = this.nodes.get(nodeId);
    if (!node) return null;
    const dot = node.el.querySelector(`.socket-dot.${direction}[data-port="${portName}"]`);
    if (!dot) return { x: node.x + (direction === "out" ? node.width : 0), y: node.y + 40 };
    const nr = node.el.getBoundingClientRect();
    const dr = dot.getBoundingClientRect();
    return {
      x: node.x + (dr.left + dr.width * 0.5 - nr.left) / this.zoom,
      y: node.y + (dr.top + dr.height * 0.5 - nr.top) / this.zoom,
    };
  }

  _bezierD(x1, y1, x2, y2) {
    const dx = Math.max(55, Math.abs(x2 - x1) * 0.48);
    const sx1 = x1 + SVG_OFFSET, sy1 = y1 + SVG_OFFSET;
    const sx2 = x2 + SVG_OFFSET, sy2 = y2 + SVG_OFFSET;
    return `M ${sx1} ${sy1} C ${sx1 + dx} ${sy1}, ${sx2 - dx} ${sy2}, ${sx2} ${sy2}`;
  }

  _updateTempWire(x2, y2) {
    if (!this.wiring) return;
    const p1 = this._getSocketWorldPos(this.wiring.fromNode, "out", this.wiring.fromPort);
    if (p1) this.wiring.tempPath.setAttribute("d", this._bezierD(p1.x, p1.y, x2, y2));
  }

  redrawEdges() {
    const temp = this.wiring?.tempPath || null;
    this.edgeSvgEl.innerHTML = "";
    for (const e of this.edges) {
      const p1 = this._getSocketWorldPos(e.fromNode, "out", e.fromPort);
      const p2 = this._getSocketWorldPos(e.toNode, "in", e.toPort);
      if (!p1 || !p2) continue;
      const d = this._bezierD(p1.x, p1.y, p2.x, p2.y);
      const color = SOCKET_COLORS[e.dtype] || "#aaa";

      const shadow = document.createElementNS("http://www.w3.org/2000/svg", "path");
      shadow.setAttribute("class", "edge-shadow");
      shadow.setAttribute("d", d);

      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("class", "edge-path");
      path.setAttribute("d", d);
      path.setAttribute("stroke", color);
      path.addEventListener("contextmenu", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const targetId = e.toNode;
        this.edges = this.edges.filter((x) => x.id !== e.id);
        this.redrawEdges();
        this.cb.onEdgesChanged?.(targetId);
        this.cb.onGraphChanged?.();
      });

      this.edgeSvgEl.append(shadow, path);
      if (this.activeEdgeIds.has(e.id)) {
        const flow = document.createElementNS("http://www.w3.org/2000/svg", "path");
        flow.setAttribute("class", "edge-flow");
        flow.setAttribute("d", d);
        this.edgeSvgEl.appendChild(flow);
      }
    }
    if (temp) this.edgeSvgEl.appendChild(temp);
  }

  fitView(pad = 44) {
    if (this.nodes.size === 0) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of this.nodes.values()) {
      const h = n.el.offsetHeight || 280;
      minX = Math.min(minX, n.x); minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + n.width); maxY = Math.max(maxY, n.y + h);
    }
    const lr = this.layerEl.getBoundingClientRect();
    const zx = (lr.width - pad * 2) / Math.max(100, maxX - minX);
    const zy = (lr.height - pad * 2) / Math.max(100, maxY - minY);
    this.zoom = Math.max(this.minZoom, Math.min(1.0, Math.min(zx, zy)));
    this.tx = lr.width * 0.5 - ((minX + maxX) * 0.5) * this.zoom;
    this.ty = lr.height * 0.5 - ((minY + maxY) * 0.5) * this.zoom;
    this._applyTransform();
    requestAnimationFrame(() => this.redrawEdges());
  }

  drawMinimap() {
    const ctx = this.minimapCtx;
    const W = this.minimapCanvas.width, H = this.minimapCanvas.height;
    ctx.clearRect(0, 0, W, H);
    if (this.nodes.size === 0) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of this.nodes.values()) {
      const h = n.el.offsetHeight || 220;
      minX = Math.min(minX, n.x); minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + n.width); maxY = Math.max(maxY, n.y + h);
    }
    minX -= 120; minY -= 120; maxX += 120; maxY += 120;
    const scale = Math.min((W - 12) / (maxX - minX), (H - 12) / (maxY - minY));
    const padX = (W - (maxX - minX) * scale) * 0.5;
    const padY = (H - (maxY - minY) * scale) * 0.5;
    this._mmBounds = { minX, minY, scale, padX, padY };

    ctx.strokeStyle = "rgba(210,210,210,0.35)";
    ctx.lineWidth = 1;
    for (const e of this.edges) {
      const a = this.nodes.get(e.fromNode), b = this.nodes.get(e.toNode);
      if (!a || !b) continue;
      ctx.beginPath();
      ctx.moveTo(padX + (a.x + a.width - minX) * scale, padY + (a.y + 40 - minY) * scale);
      ctx.lineTo(padX + (b.x - minX) * scale, padY + (b.y + 40 - minY) * scale);
      ctx.stroke();
    }
    for (const n of this.nodes.values()) {
      const h = n.el.offsetHeight || 220;
      ctx.fillStyle = NODE_MINIMAP_COLORS[n.type] || "#666";
      ctx.fillRect(padX + (n.x - minX) * scale, padY + (n.y - minY) * scale, Math.max(4, n.width * scale), Math.max(4, h * scale));
    }
    const lr = this.layerEl.getBoundingClientRect();
    ctx.strokeStyle = "#E87D0D";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(
      padX + (-this.tx / this.zoom - minX) * scale,
      padY + (-this.ty / this.zoom - minY) * scale,
      (lr.width / this.zoom) * scale,
      (lr.height / this.zoom) * scale
    );
  }

  clear() {
    for (const id of Array.from(this.nodes.keys())) this.cb.onNodeRemoved?.(id);
    this.nodes.clear();
    this.edges = [];
    this.activeEdgeIds.clear();
    this.nodesEl.innerHTML = "";
    this.edgeSvgEl.innerHTML = "";
    this.cb.onTransform?.();
  }

  serialize() {
    return {
      tx: this.tx, ty: this.ty, zoom: this.zoom,
      nodes: Array.from(this.nodes.values()).map((n) => ({
        id: n.id, type: n.type, x: n.x, y: n.y, width: n.width, collapsed: n.collapsed, data: n.data,
      })),
      edges: this.edges.map((e) => ({ ...e })),
    };
  }
}
