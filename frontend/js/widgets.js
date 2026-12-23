import * as THREE from "three";

/**
 * Blender-style drag-to-scrub numeric slider input.
 * Drag horizontally to scrub; double-click to type an exact value.
 */
export function createScrubber(container, opts) {
  const {
    min = 0,
    max = 1,
    step = 0.01,
    value = 0.5,
    unit = "",
    decimals = 2,
    onChange = () => {},
  } = opts;

  let cur = clamp(value, min, max);

  const el = document.createElement("div");
  el.className = "bl-num";
  const fill = document.createElement("div");
  fill.className = "bl-num-fill";
  const valSpan = document.createElement("span");
  valSpan.className = "bl-num-val";
  const unitSpan = document.createElement("span");
  unitSpan.className = "bl-num-unit";
  unitSpan.textContent = unit;

  el.append(fill, valSpan, unitSpan);
  container.innerHTML = "";
  container.appendChild(el);

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function render() {
    const pct = max > min ? ((cur - min) / (max - min)) * 100 : 0;
    fill.style.width = `${clamp(pct, 0, 100)}%`;
    valSpan.textContent = cur.toFixed(decimals);
  }

  function setValue(v, fire = false) {
    const snapped = Math.round(clamp(Number(v), min, max) / step) * step;
    cur = Number(snapped.toFixed(decimals));
    render();
    if (fire) onChange(cur);
  }

  let dragging = false;
  let startX = 0;
  let startVal = cur;
  let moved = false;

  el.addEventListener("pointerdown", (e) => {
    if (e.target.tagName === "INPUT") return;
    dragging = true;
    moved = false;
    startX = e.clientX;
    startVal = cur;
    el.setPointerCapture(e.pointerId);
  });

  el.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - startX;
    if (Math.abs(dx) > 2) moved = true;
    if (!moved) return;
    const range = max - min;
    const sensitivity = e.shiftKey ? 0.15 : 1.0;
    const next = startVal + (dx / 160) * range * sensitivity;
    setValue(next, true);
  });

  el.addEventListener("pointerup", (e) => {
    if (!dragging) return;
    dragging = false;
    el.releasePointerCapture(e.pointerId);
  });

  el.addEventListener("dblclick", () => {
    const inp = document.createElement("input");
    inp.className = "bl-num-edit";
    inp.type = "number";
    inp.step = String(step);
    inp.value = String(cur);
    el.appendChild(inp);
    inp.focus();
    inp.select();

    const commit = () => {
      const parsed = parseFloat(inp.value);
      if (Number.isFinite(parsed)) setValue(parsed, true);
      inp.remove();
    };
    inp.addEventListener("blur", commit);
    inp.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") commit();
      if (ev.key === "Escape") inp.remove();
    });
  });

  render();
  return {
    get value() {
      return cur;
    },
    setValue,
  };
}

/**
 * Interactive Blender-style XYZ orientation gizmo rendered in crisp SVG.
 */
export function createAxisGizmo(svgEl, onSnapAxis) {
  const axes = [
    { key: "x", label: "X", vec: new THREE.Vector3(1, 0, 0), color: "#E04F5F", positive: true },
    { key: "y", label: "Y", vec: new THREE.Vector3(0, 1, 0), color: "#72B84A", positive: true },
    { key: "z", label: "Z", vec: new THREE.Vector3(0, 0, 1), color: "#4D8CE6", positive: true },
    { key: "-x", label: "", vec: new THREE.Vector3(-1, 0, 0), color: "#8A333E", positive: false },
    { key: "-y", label: "", vec: new THREE.Vector3(0, -1, 0), color: "#446D2E", positive: false },
    { key: "-z", label: "", vec: new THREE.Vector3(0, 0, -1), color: "#31588F", positive: false },
  ];

  const invQ = new THREE.Quaternion();
  const tmp = new THREE.Vector3();
  const radius = 28;

  // Background circle
  const bg = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  bg.setAttribute("cx", "0");
  bg.setAttribute("cy", "0");
  bg.setAttribute("r", "37");
  bg.setAttribute("fill", "rgba(32, 32, 32, 0.45)");
  bg.setAttribute("stroke", "rgba(255,255,255,0.08)");
  bg.setAttribute("stroke-width", "1");
  svgEl.appendChild(bg);

  const layer = document.createElementNS("http://www.w3.org/2000/svg", "g");
  svgEl.appendChild(layer);

  const nodes = axes.map((a) => {
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.classList.add("gizmo-node");
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", "0");
    line.setAttribute("y1", "0");
    line.setAttribute("stroke", a.color);
    line.setAttribute("stroke-width", a.positive ? "2" : "1");
    line.setAttribute("opacity", a.positive ? "0.95" : "0.35");

    const circ = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circ.setAttribute("r", a.positive ? "8" : "5.5");
    circ.setAttribute("fill", a.color);

    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("dominant-baseline", "central");
    text.setAttribute("fill", "#111");
    text.setAttribute("font-size", "9");
    text.setAttribute("font-weight", "700");
    text.textContent = a.label;

    if (a.positive) g.appendChild(line);
    g.append(circ, text);
    g.addEventListener("click", (e) => {
      e.stopPropagation();
      onSnapAxis(a.key);
    });
    return { ...a, g, line, circ, text, depth: 0 };
  });

  function update(camera) {
    invQ.copy(camera.quaternion).invert();
    for (const n of nodes) {
      tmp.copy(n.vec).applyQuaternion(invQ);
      const sx = tmp.x * radius;
      const sy = -tmp.y * radius;
      n.depth = tmp.z;
      n.line.setAttribute("x2", sx.toFixed(1));
      n.line.setAttribute("y2", sy.toFixed(1));
      n.circ.setAttribute("cx", sx.toFixed(1));
      n.circ.setAttribute("cy", sy.toFixed(1));
      n.text.setAttribute("x", sx.toFixed(1));
      n.text.setAttribute("y", sy.toFixed(1));
    }
    nodes.sort((a, b) => a.depth - b.depth);
    for (const n of nodes) layer.appendChild(n.g);
  }

  return { update };
}
