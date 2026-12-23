import { API, connectEventSocket, openNativeSimSocket, openSimSocket } from "./api.js";
import { InfiniteNodeGraph } from "./canvas_graph.js";
import { UnifiedStudioRenderer } from "./viewport.js";
import { createScrubber } from "./widgets.js";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  env: null,
  secrets: null,
  jobId: null,
  nodesState: {}, // nodeId -> persisted backend state.json
  viewMode: "canvas",
  simStreams: new Map(), // mjNodeId -> { ws, engine, nworld, playing, stats, onUpdate }
  nativeStreams: new Map(), // mjNodeId -> { ws, playing }
  activeStudioNodeId: null,
  focusedPreviewNodeId: null,
  focusedSimNodeId: null,
  activeImageNodeId: "n_img_1",
  nodeCounter: 20,
  saveTimer: null,
  ctxPos: { x: 420, y: 220 },
};

const renderer = new UnifiedStudioRenderer(
  $("#shared-webgl-canvas"),
  $("#workspace-stage"),
  $("#focus-stage"),
  $("#focus-overlays"),
  $("#focus-gizmo-svg")
);

const graph = new InfiniteNodeGraph(
  $("#canvas-layer"),
  $("#graph-world"),
  $("#edge-svg"),
  $("#nodes-container"),
  $("#minimap-canvas"),
  {
    onTransform: () => renderer.markDirty(3),
    onGraphChanged: () => scheduleSaveGraph(),
    onNodeSelected: (nodeId) => {
      const n = nodeId ? graph.nodes.get(nodeId) : null;
      if (n && n.type === "image_gen" && state.jobId) {
        state.activeImageNodeId = nodeId;
        API.setInboxTarget(state.jobId, nodeId).catch(() => {});
      }
    },
    onNodeRemoved: (nodeId) => {
      stopNodeSim(nodeId);
      stopNativeSim(nodeId);
      if (state.activeStudioNodeId === nodeId) {
        state.activeStudioNodeId = null;
        API.stopMujocoStudio().catch(() => {});
      }
      renderer.unregisterSlot(nodeId);
    },
    onEdgesChanged: (targetNodeId) => {
      const target = graph.nodes.get(targetNodeId);
      if (!target) return;
      if (target.type === "image_gen") target.el._syncUpstreamPrompt?.();
      if (target.type === "mujoco_sim") target.el._onInputsChanged?.(true);
    },
  }
);

// ---------- Console ----------
function appendLog(entry) {
  const drawer = $("#console-drawer");
  const line = document.createElement("div");
  line.className = "log-line";
  const ts = entry.ts || new Date().toTimeString().slice(0, 8);
  const lvl = entry.level || "info";
  line.innerHTML = `<span class="log-ts">[${ts}]</span><span class="log-${lvl}"></span>`;
  line.lastElementChild.textContent = entry.message;
  drawer.appendChild(line);
  drawer.scrollTop = drawer.scrollHeight;
  const strip = $("#status-last-log");
  strip.textContent = `[${ts}] ${entry.message}`;
  strip.className = `log-${lvl}`;
}
$("#status-strip").addEventListener("click", () => {
  $("#console-bar").classList.toggle("open");
  setTimeout(() => renderer.resize(), 30);
});

function scheduleSaveGraph() {
  if (!state.jobId) return;
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(() => {
    API.saveGraph(state.jobId, graph.serialize()).catch(() => {});
  }, 500);
}

// ---------- Default Clean 6-Node Linear Starter Graph ----------
function defaultGraphSpec() {
  return {
    nodes: [
      { id: "n_prompt_1", type: "prompt_opt", x: 20, y: 120, width: 270, data: { title: "01 · Prompt 优化 (DeepSeek)" } },
      { id: "n_img_1", type: "image_gen", x: 335, y: 95, width: 278, data: { title: "02 · 生图 (Banana / 本地)", mode: "banana_manual" } },
      { id: "n_tripo_1", type: "tripo_mesh", x: 658, y: 125, width: 252, data: { title: "03 · Tripo 3D", mode: "demo_preset", preset: "ceramic_mug" } },
      { id: "n_bl_1", type: "blender_process", x: 955, y: 45, width: 336, data: { title: "04 · Blender 5.2 (杯子)", shading: "material" } },
      { id: "n_mj_1", type: "mujoco_sim", x: 1345, y: 20, width: 356, data: { title: "05 · MuJoCo 场景预览", engine: "win", nworld: 1, autostart: true, objProps: {} } },
      { id: "n_exp_1", type: "dual_export", x: 1755, y: 145, width: 272, data: { title: "06 · 双侧导出" } },
    ],
    edges: [
      { fromNode: "n_prompt_1", fromPort: "prompt", toNode: "n_img_1", toPort: "prompt", dtype: "prompt" },
      { fromNode: "n_img_1", fromPort: "image", toNode: "n_tripo_1", toPort: "image", dtype: "image" },
      { fromNode: "n_tripo_1", fromPort: "mesh", toNode: "n_bl_1", toPort: "mesh", dtype: "mesh" },
      { fromNode: "n_bl_1", fromPort: "asset", toNode: "n_mj_1", toPort: "assets", dtype: "asset" },
      { fromNode: "n_mj_1", fromPort: "mjcf", toNode: "n_exp_1", toPort: "mjcf", dtype: "mjcf" },
    ],
  };
}

// ---------- Per-Node MuJoCo Physics Streams ----------
function stopNodeSim(nodeId) {
  const s = state.simStreams.get(nodeId);
  if (!s) return;
  try { s.ws?.close(); } catch {}
  state.simStreams.delete(nodeId);
  graph.setNodeFlowActive(nodeId, false);
  const node = graph.nodes.get(nodeId);
  node?.el.classList.remove("running");
}

function stopNativeSim(nodeId) {
  const s = state.nativeStreams.get(nodeId);
  if (!s) return;
  try { s.ws?.close(); } catch {}
  state.nativeStreams.delete(nodeId);
  graph.setNodeFlowActive(nodeId, false);
  const node = graph.nodes.get(nodeId);
  node?.el.classList.remove("running");
}

function sendNativeCmd(nodeId, payload) {
  const s = state.nativeStreams.get(nodeId);
  if (s?.ws && s.ws.readyState === WebSocket.OPEN) {
    s.ws.send(JSON.stringify(payload));
  }
}

function sendNodeSimCmd(nodeId, payload) {
  const s = state.simStreams.get(nodeId);
  if (s?.ws && s.ws.readyState === WebSocket.OPEN) {
    s.ws.send(JSON.stringify(payload));
  }
}

function startNodeSim(nodeId, engine, nworld, onUpdate) {
  stopNodeSim(nodeId);
  const mjSt = state.nodesState[nodeId];
  if (!state.jobId || !mjSt?.model_xml_url) {
    appendLog({ level: "warn", message: `[${nodeId}] Scene model.xml not built yet. Connect Blender node(s) & click Rebuild.` });
    return;
  }

  const nw = engine === "wsl" ? nworld : 1;
  const node = graph.nodes.get(nodeId);
  node?.el.classList.add("running");
  const dot = node?.el.querySelector(".node-status-dot");
  if (dot) dot.className = "node-status-dot live";
  graph.setNodeFlowActive(nodeId, true);

  const entry = {
    ws: null, engine, nworld: nw, playing: true,
    stats: { time: 0, contacts: 0, stepMs: 0, nan: 0, label: engine === "wsl" ? `WSL2 Warp ×${nw}` : "Win 4.2" },
    onUpdate,
  };

  const ws = openSimSocket(state.jobId, nodeId, engine, nw, {
    onMessage: (msg) => {
      if (msg.type === "ready") {
        entry.stats.label = msg.engine;
        entry.onUpdate?.(entry);
      } else if (msg.type === "frame") {
        entry.stats.time = msg.sim_time;
        entry.stats.contacts = msg.contacts;
        entry.stats.stepMs = msg.step_ms;
        entry.stats.nan = msg.nan_count;
        renderer.applySlotPhysicsPoses(nodeId, msg.poses);
        entry.onUpdate?.(entry);
        if (state.focusedSimNodeId === nodeId) {
          $("#ft-readout").textContent = `t=${msg.sim_time.toFixed(2)}s | con=${msg.contacts} | ${msg.step_ms.toFixed(1)}ms | ${entry.stats.label}`;
        }
      } else if (msg.type === "error") {
        appendLog({ level: "error", message: `[${nodeId}] ${msg.message}` });
      }
    },
    onClose: () => {
      if (state.simStreams.get(nodeId)?.ws === ws) {
        state.simStreams.delete(nodeId);
        graph.setNodeFlowActive(nodeId, false);
        node?.el.classList.remove("running");
        if (dot) dot.className = "node-status-dot done";
        entry.onUpdate?.(null);
      }
    },
  });

  entry.ws = ws;
  state.simStreams.set(nodeId, entry);
  if (!state.focusedSimNodeId) state.focusedSimNodeId = nodeId;
}

// ---------- Upstream / Downstream Cascade Helper ----------
async function cascadeFromNode(nodeId) {
  const outgoing = graph.getOutgoing(nodeId);
  for (const edge of outgoing) {
    const downstream = graph.nodes.get(edge.toNode);
    if (!downstream) continue;
    if (downstream.type === "image_gen") {
      downstream.el._syncUpstreamPrompt?.();
    } else if (downstream.type === "blender_process") {
      await downstream.el._runNode?.();
    } else if (downstream.type === "mujoco_sim") {
      await downstream.el._onInputsChanged?.(true);
    }
  }
}

// ---------- Node Shell ----------
function makeNodeShell(spec, title, inSock, outSock) {
  const el = document.createElement("div");
  el.className = "bl-node";
  el.dataset.id = spec.id;
  el.dataset.type = spec.type;

  const inHtml = inSock
    ? `<div class="socket-wrap"><span class="socket-dot in ${inSock.multi ? "multi" : ""}" data-port="${inSock.port}" data-dtype="${inSock.dtype}" title="Input: ${inSock.label} (dbl-click to disconnect)"></span><span>${inSock.label}</span></div>`
    : `<div></div>`;
  const outHtml = outSock
    ? `<div class="socket-wrap"><span>${outSock.label}</span><span class="socket-dot out" data-port="${outSock.port}" data-dtype="${outSock.dtype}" title="Drag to wire: ${outSock.label}"></span></div>`
    : `<div></div>`;

  el.innerHTML = `
    <div class="node-header">
      <div class="node-hdr-left">
        <span class="node-status-dot"></span>
        <span class="node-title">${title}</span>
      </div>
      <div class="node-hdr-actions">
        <button class="node-icon-btn btn-collapse" title="Collapse/Expand">▾</button>
        <button class="node-icon-btn btn-del" title="Remove Node">×</button>
      </div>
    </div>
    <div class="node-sockets">${inHtml}${outHtml}</div>
    <div class="node-body"></div>
  `;

  el.querySelector(".btn-collapse").addEventListener("click", (e) => {
    e.stopPropagation();
    const n = graph.nodes.get(spec.id);
    if (!n) return;
    n.collapsed = !n.collapsed;
    el.classList.toggle("collapsed", n.collapsed);
    e.currentTarget.textContent = n.collapsed ? "▸" : "▾";
    graph.redrawEdges();
    graph.drawMinimap();
    renderer.markDirty(4);
  });
  el.querySelector(".btn-del").addEventListener("click", (e) => {
    e.stopPropagation();
    graph.removeNode(spec.id);
  });
  return el;
}

// ---------- Build Each of the 6 Real Node Types ----------
function buildNodeElement(spec) {
  const st = state.nodesState[spec.id] || {};

  // ===== 01 · DEEPSEEK PROMPT OPTIMIZER =====
  if (spec.type === "prompt_opt") {
    const el = makeNodeShell(spec, spec.data.title || "01 · Prompt 优化 (DeepSeek)", null, { port: "prompt", dtype: "prompt", label: "Prompt" });
    const body = el.querySelector(".node-body");
    body.innerHTML = `
      <input class="bl-input inp-idea" placeholder="输入中文想法，例如：带防滑纹路的机械夹爪..." value="${(st.idea || "").replace(/"/g, "&quot;")}" />
      <div style="display:flex;gap:10px;">
        <label class="check-row"><input type="checkbox" class="chk-mv" ${st.multiview ? "checked" : ""} /> 4 视图</label>
        <label class="check-row"><input type="checkbox" class="chk-alpha" checked /> 透明/白底</label>
      </div>
      <button class="bl-btn orange full btn-opt">✨ DeepSeek 优化提示词</button>
      <textarea class="bl-textarea txt-pos" placeholder="优化后的英文 Positive Prompt（可直接编辑）...">${st.positive_prompt || ""}</textarea>
      <input class="bl-input inp-neg" placeholder="Negative Prompt..." value="${(st.negative_prompt || "").replace(/"/g, "&quot;")}" />
      <div class="n-badge-box note-box" style="display:${st.notes ? "block" : "none"};">${st.notes || ""}</div>
    `;

    const inpIdea = body.querySelector(".inp-idea");
    const txtPos = body.querySelector(".txt-pos");
    const inpNeg = body.querySelector(".inp-neg");
    const noteBox = body.querySelector(".note-box");

    const pushDownstream = () => {
      state.nodesState[spec.id] = {
        ...(state.nodesState[spec.id] || {}),
        kind: "prompt",
        idea: inpIdea.value,
        positive_prompt: txtPos.value,
        negative_prompt: inpNeg.value,
        multiview: body.querySelector(".chk-mv").checked,
      };
      for (const e of graph.getOutgoing(spec.id)) {
        graph.nodes.get(e.toNode)?.el._syncUpstreamPrompt?.();
      }
    };

    txtPos.addEventListener("input", pushDownstream);
    inpNeg.addEventListener("input", pushDownstream);
    txtPos.addEventListener("blur", () => {
      if (state.jobId) API.savePrompt(state.jobId, spec.id, state.nodesState[spec.id]).catch(() => {});
    });

    body.querySelector(".btn-opt").addEventListener("click", async () => {
      const idea = inpIdea.value.trim();
      if (!idea) { appendLog({ level: "warn", message: "请先输入你想生成的物体描述。" }); return; }
      const btn = body.querySelector(".btn-opt");
      btn.disabled = true;
      btn.textContent = "⏳ DeepSeek 优化中...";
      el.classList.add("running");
      try {
        const res = await API.optimizePrompt(state.jobId, spec.id, {
          idea,
          multiview: body.querySelector(".chk-mv").checked,
          transparent_bg: body.querySelector(".chk-alpha").checked,
        });
        state.nodesState[spec.id] = res;
        txtPos.value = res.positive_prompt || "";
        inpNeg.value = res.negative_prompt || "";
        if (res.notes) {
          noteBox.style.display = "block";
          noteBox.className = "n-badge-box ok note-box";
          noteBox.textContent = res.notes;
        }
        el.querySelector(".node-status-dot").className = "node-status-dot done";
        pushDownstream();
      } catch (err) {
        noteBox.style.display = "block";
        noteBox.className = "n-badge-box err note-box";
        noteBox.textContent = err.message;
        if (err.message.includes("API Key")) openSecretsModal();
      } finally {
        btn.disabled = false;
        btn.textContent = "✨ DeepSeek 优化提示词";
        el.classList.remove("running");
      }
    });

    el._refresh = (nst) => {
      if (!nst) return;
      if (nst.positive_prompt) el.querySelector(".node-status-dot").className = "node-status-dot done";
    };
    return el;
  }

  // ===== 02 · MULTI-SOURCE IMAGE NODE =====
  if (spec.type === "image_gen") {
    const mode = spec.data.mode || "banana_manual";
    const el = makeNodeShell(
      spec,
      spec.data.title || "02 · 生图 (Banana / 本地)",
      { port: "prompt", dtype: "prompt", label: "Prompt" },
      { port: "image", dtype: "image", label: "Image" }
    );
    const body = el.querySelector(".node-body");
    body.innerHTML = `
      <div class="n-row">
        <span class="n-label">生图来源</span>
        <select class="bl-select sel-mode">
          <option value="banana_manual" ${mode === "banana_manual" ? "selected" : ""}>Banana 3 手动 (复制+Ctrl+V)</option>
          <option value="local_diffusers" ${mode === "local_diffusers" ? "selected" : ""}>本地模型 (Diffusers 子进程)</option>
          <option value="comfyui" ${mode === "comfyui" ? "selected" : ""}>本地 ComfyUI API (:8188)</option>
          <option value="openai_image" ${mode === "openai_image" ? "selected" : ""}>本地 OpenAI 兼容生图 API</option>
        </select>
      </div>

      <div class="node-img-box" title="点击上传，或选中后 Ctrl+V 直接粘贴图片">
        <img class="img-prev" style="display:none;" alt="Preview" />
        <div class="node-img-placeholder"><b>Ctrl+V</b> 粘贴 Banana 3 图片<br/>点击上传 / 扔进 <code>workspace/inbox/</code></div>
        <input type="file" class="img-file" accept="image/*" hidden />
      </div>

      <div class="mode-banana">
        <div class="n-badge-box upstream-p" style="max-height:54px;overflow-y:auto;">(连入 01 Prompt 节点后自动显示)</div>
        <div class="n-btn-row" style="margin-top:5px;">
          <button class="bl-btn orange xs btn-copy-up">复制上游 Prompt</button>
          <button class="bl-btn xs btn-up-img">本地选图</button>
        </div>
      </div>

      <div class="mode-local" style="display:none;flex-direction:column;gap:5px;">
        <input class="bl-input inp-model" placeholder="模型路径/名称 (留空用设置默认值)" value="${spec.data.model || ""}" />
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;">
          <input class="bl-input inp-steps" type="number" value="${spec.data.steps || 4}" title="Inference Steps" placeholder="Steps" />
          <input class="bl-input inp-size" type="number" value="${spec.data.size || 768}" step="128" title="Resolution" placeholder="Size" />
        </div>
        <button class="bl-btn green full btn-gen-local">▶ 本地生图 (完后释放显存)</button>
      </div>

      <label class="check-row"><input type="checkbox" class="chk-crop" checked /> 自动裁切居中补正方形 (提升 Tripo 效果)</label>
    `;

    const selMode = body.querySelector(".sel-mode");
    const boxBanana = body.querySelector(".mode-banana");
    const boxLocal = body.querySelector(".mode-local");
    const upPromptBox = body.querySelector(".upstream-p");
    const fileInp = body.querySelector(".img-file");
    const chkCrop = body.querySelector(".chk-crop");

    const getUpstreamPrompt = () => {
      const inc = graph.getIncoming(spec.id, "prompt");
      if (!inc.length) return { pos: "", neg: "" };
      const pst = state.nodesState[inc[0].fromNode] || {};
      return { pos: pst.positive_prompt || pst.idea || "", neg: pst.negative_prompt || "" };
    };

    const syncModeUi = () => {
      const m = selMode.value;
      spec.data.mode = m;
      boxBanana.style.display = m === "banana_manual" ? "block" : "none";
      boxLocal.style.display = m === "banana_manual" ? "none" : "flex";
    };
    selMode.addEventListener("change", () => { syncModeUi(); scheduleSaveGraph(); });
    syncModeUi();

    el._syncUpstreamPrompt = () => {
      const { pos } = getUpstreamPrompt();
      upPromptBox.textContent = pos || "(未连接 01 Prompt 节点，或提示词为空)";
    };

    body.querySelector(".node-img-box").addEventListener("click", () => fileInp.click());
    body.querySelector(".btn-up-img").addEventListener("click", () => fileInp.click());
    fileInp.addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f || !state.jobId) return;
      try {
        const res = await API.uploadImage(state.jobId, spec.id, f, chkCrop.checked);
        state.nodesState[spec.id] = res;
        el._refresh(res);
      } catch (err) {
        appendLog({ level: "error", message: err.message });
      }
      e.target.value = "";
    });

    body.querySelector(".btn-copy-up").addEventListener("click", async () => {
      const { pos } = getUpstreamPrompt();
      if (!pos) { appendLog({ level: "warn", message: "上游没有提示词，请先在 01 节点优化或填写提示词。" }); return; }
      await navigator.clipboard.writeText(pos);
      appendLog({ level: "ok", message: `[${spec.id}] 已复制 Prompt！去 Banana 3 网页/反重力生图后，直接回来按 Ctrl+V 粘贴。` });
    });

    body.querySelector(".btn-gen-local").addEventListener("click", async () => {
      const { pos, neg } = getUpstreamPrompt();
      if (!pos) { appendLog({ level: "warn", message: "请先连入 01 Prompt 节点并生成提示词。" }); return; }
      const btn = body.querySelector(".btn-gen-local");
      btn.disabled = true;
      btn.textContent = "⏳ 本地模型推理中...";
      el.classList.add("running");
      try {
        const res = await API.generateImage(state.jobId, spec.id, {
          mode: selMode.value,
          prompt: pos,
          negative_prompt: neg,
          model: body.querySelector(".inp-model").value.trim() || null,
          steps: parseInt(body.querySelector(".inp-steps").value, 10) || 4,
          size: parseInt(body.querySelector(".inp-size").value, 10) || 768,
          auto_crop: chkCrop.checked,
        });
        state.nodesState[spec.id] = res;
        el._refresh(res);
      } catch (err) {
        appendLog({ level: "error", message: err.message });
      } finally {
        btn.disabled = false;
        btn.textContent = "▶ 本地生图 (完后释放显存)";
        el.classList.remove("running");
      }
    });

    el._refresh = (nst) => {
      el._syncUpstreamPrompt();
      const imgEl = body.querySelector(".img-prev");
      const ph = body.querySelector(".node-img-placeholder");
      const dot = el.querySelector(".node-status-dot");
      if (nst?.image_url) {
        imgEl.src = `${nst.image_url}?t=${Date.now()}`;
        imgEl.style.display = "block";
        ph.style.display = "none";
        dot.className = "node-status-dot done";
      } else {
        imgEl.style.display = "none";
        ph.style.display = "block";
        dot.className = "node-status-dot";
      }
    };
    return el;
  }

  // ===== 03 · TRIPO 3D (REAL v3 API / LOCAL UPLOAD / DEMO) =====
  if (spec.type === "tripo_mesh") {
    const mode = spec.data.mode || "demo_preset";
    const preset = spec.data.preset || "ceramic_mug";
    const el = makeNodeShell(
      spec,
      spec.data.title || "03 · Tripo 3D",
      { port: "image", dtype: "image", label: "Image" },
      { port: "mesh", dtype: "mesh", label: "Raw Mesh" }
    );
    const body = el.querySelector(".node-body");
    const presets = state.env?.demo_presets || [
      { id: "ceramic_mug", label: "Ceramic Mug (Concave)" },
      { id: "u_bracket", label: "Industrial U-Bracket" },
      { id: "mini_stool", label: "4-Leg Mini Table" },
    ];
    const presetOpts = presets.map((p) => `<option value="${p.id}" ${p.id === preset ? "selected" : ""}>${p.label}</option>`).join("");

    body.innerHTML = `
      <div class="n-row">
        <span class="n-label">模式</span>
        <select class="bl-select sel-tmode">
          <option value="tripo_v3" ${mode === "tripo_v3" ? "selected" : ""}>Tripo v3 真 API (付费)</option>
          <option value="demo_preset" ${mode === "demo_preset" ? "selected" : ""}>示例凹面模型 (0 费用)</option>
        </select>
      </div>
      <div class="t-demo-row n-row">
        <span class="n-label">内置示例</span>
        <select class="bl-select sel-preset">${presetOpts}</select>
      </div>
      <label class="check-row t-pbr-row" style="display:none;"><input type="checkbox" class="chk-pbr" checked /> 启用 HD PBR 贴图</label>
      <button class="bl-btn orange full btn-run-tripo">▶ 生成 3D 并自动更新下游</button>
      <div class="prog-track"><div class="prog-bar"></div></div>
      <label class="bl-btn full" style="cursor:pointer;">
        上传本地 .glb / .obj / .stl
        <input type="file" class="mesh-file" accept=".glb,.gltf,.obj,.stl" hidden />
      </label>
      <div class="n-badge-box mesh-info">未生成网格</div>
    `;

    const selMode = body.querySelector(".sel-tmode");
    const selPreset = body.querySelector(".sel-preset");
    const demoRow = body.querySelector(".t-demo-row");
    const pbrRow = body.querySelector(".t-pbr-row");
    const progTrack = body.querySelector(".prog-track");
    const progBar = body.querySelector(".prog-bar");

    const syncTMode = () => {
      const m = selMode.value;
      spec.data.mode = m;
      demoRow.style.display = m === "demo_preset" ? "grid" : "none";
      pbrRow.style.display = m === "tripo_v3" ? "flex" : "none";
      body.querySelector(".btn-run-tripo").textContent =
        m === "tripo_v3" ? "▶ 提交 Tripo v3 API (计费)" : "▶ 生成示例 GLB 并刷新下游";
    };
    selMode.addEventListener("change", () => { syncTMode(); scheduleSaveGraph(); });
    selPreset.addEventListener("change", () => { spec.data.preset = selPreset.value; scheduleSaveGraph(); });
    syncTMode();

    el._setProgress = (pct, msg) => {
      progTrack.classList.add("visible");
      progBar.style.width = `${pct}%`;
      body.querySelector(".mesh-info").textContent = msg;
    };

    const runTripo = async () => {
      if (!state.jobId) return;
      const m = selMode.value;
      let srcImgNodeId = null;
      if (m === "tripo_v3") {
        const inc = graph.getIncoming(spec.id, "image");
        if (!inc.length) { appendLog({ level: "warn", message: "请先将 02 生图节点连入此 Tripo 节点的 Image 端口。" }); return; }
        srcImgNodeId = inc[0].fromNode;
        if (!confirm("确认提交图片到 Tripo3D v3 官方 API？这将消耗你的 Tripo 额度。")) return;
      }

      const btn = body.querySelector(".btn-run-tripo");
      btn.disabled = true;
      el.classList.add("running");
      graph.setNodeFlowActive(spec.id, true);
      try {
        const res = await API.runTripo(state.jobId, spec.id, {
          mode: m,
          preset: selPreset.value,
          source_image_node_id: srcImgNodeId,
          pbr: body.querySelector(".chk-pbr").checked,
        });
        state.nodesState[spec.id] = res;
        el._refresh(res);
        // AUTO-CASCADE to connected Blender -> MuJoCo nodes!
        await cascadeFromNode(spec.id);
      } catch (err) {
        body.querySelector(".mesh-info").className = "n-badge-box err mesh-info";
        body.querySelector(".mesh-info").textContent = err.message;
        if (err.message.includes("API Key")) openSecretsModal();
      } finally {
        btn.disabled = false;
        el.classList.remove("running");
        graph.setNodeFlowActive(spec.id, false);
        setTimeout(() => progTrack.classList.remove("visible"), 1200);
      }
    };
    el._runNode = runTripo;
    body.querySelector(".btn-run-tripo").addEventListener("click", runTripo);

    body.querySelector(".mesh-file").addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f || !state.jobId) return;
      el.classList.add("running");
      try {
        const res = await API.uploadMesh(state.jobId, spec.id, f);
        state.nodesState[spec.id] = res;
        el._refresh(res);
        await cascadeFromNode(spec.id);
      } catch (err) {
        appendLog({ level: "error", message: err.message });
      } finally {
        el.classList.remove("running");
        e.target.value = "";
      }
    });

    el._refresh = (nst) => {
      const dot = el.querySelector(".node-status-dot");
      const info = body.querySelector(".mesh-info");
      if (nst?.mesh_file) {
        dot.className = "node-status-dot done";
        info.className = "n-badge-box ok mesh-info";
        info.textContent = `${nst.label || nst.mesh_file} (${nst.provider})`;
      } else {
        dot.className = "node-status-dot";
        info.className = "n-badge-box mesh-info";
        info.textContent = "等待生成或上传 .glb";
      }
    };
    return el;
  }

  // ===== 04 · BLENDER 5.2 + COACD (PER-NODE ISOLATED + LIVE SCALE PREVIEW + DIRTY BADGE) =====
  if (spec.type === "blender_process") {
    const el = makeNodeShell(
      spec,
      spec.data.title || "04 · Blender 5.2 + CoACD",
      { port: "mesh", dtype: "mesh", label: "Raw Mesh" },
      { port: "asset", dtype: "asset", label: "Asset + Hulls" }
    );
    const body = el.querySelector(".node-body");
    body.innerHTML = `
      <div class="node-3d-frame">
        <div class="node-3d-bar">
          <div class="mini-seg shade-seg">
            <button data-sh="wire">Wire</button>
            <button data-sh="solid">Solid</button>
            <button data-sh="material" class="active">Mat</button>
            <button data-sh="collision">Hull</button>
          </div>
          <div style="display:flex;gap:3px;">
            <button class="bl-btn xs btn-bl-render" title="查看 Blender 5.2 渲染图">Render</button>
            <button class="bl-btn xs btn-bl-focus" title="放大到全屏/分屏/四视图">⤢</button>
          </div>
        </div>
        <div class="node-3d-slot"></div>
        <div class="node-3d-bar bottom">
          <span class="node-3d-meta bl-meta">拖拽旋转 · Alt+滚轮缩放</span>
          <button class="bl-btn xs btn-bl-gui">Blender GUI</button>
        </div>
      </div>

      <div class="n-row">
        <span class="n-label">朝向修正</span>
        <select class="bl-select bl-axis">
          <option value="keep">保持原状</option>
          <option value="yup_to_zup">Y-up → Z-up (+90° X)</option>
          <option value="rot_x_neg90">绕 X 旋转 -90°</option>
          <option value="rot_z_90">绕 Z 旋转 +90°</option>
          <option value="rot_z_180">绕 Z 旋转 180°</option>
        </select>
      </div>
      <div class="n-row"><span class="n-label">目标高度</span><div class="sc-h"></div></div>
      <div class="n-row"><span class="n-label">减面比例</span><div class="sc-d"></div></div>
      <div class="n-row"><span class="n-label">CoACD 精度</span><div class="sc-c"></div></div>
      <label class="check-row"><input type="checkbox" class="bl-snap" checked /> 底面贴齐 z=0 &amp; CoACD 凸分解</label>
      <button class="bl-btn orange full btn-run-bl">▶ Run Blender + CoACD</button>
    `;

    const cfg = st.config || spec.data.config || {};
    const btnRun = body.querySelector(".btn-run-bl");
    const dot = el.querySelector(".node-status-dot");

    const markDirtyParam = () => {
      btnRun.className = "bl-btn dirty full btn-run-bl";
      btnRun.textContent = "● 参数已改 — 点击运行生效";
      dot.className = "node-status-dot dirty";
    };

    const scH = createScrubber(body.querySelector(".sc-h"), {
      min: 0.02, max: 0.8, step: 0.005, value: cfg.target_height ?? 0.14, unit: "m", decimals: 3,
      onChange: (v) => {
        renderer.setPreviewTempHeight(spec.id, v);
        markDirtyParam();
      },
    });
    const scD = createScrubber(body.querySelector(".sc-d"), {
      min: 0.1, max: 1.0, step: 0.05, value: cfg.decimate_ratio ?? 1.0, unit: "×", decimals: 2,
      onChange: markDirtyParam,
    });
    const scC = createScrubber(body.querySelector(".sc-c"), {
      min: 0.02, max: 0.25, step: 0.005, value: cfg.coacd_threshold ?? 0.08, unit: "thr", decimals: 3,
      onChange: markDirtyParam,
    });
    body.querySelector(".bl-axis").value = cfg.axis_mode || "keep";
    body.querySelector(".bl-axis").addEventListener("change", markDirtyParam);
    body.querySelector(".bl-snap").addEventListener("change", markDirtyParam);

    const slotEl = body.querySelector(".node-3d-slot");
    renderer.registerSlot(spec.id, "preview", slotEl, { shading: spec.data.shading || "material", showHulls: true });

    body.querySelectorAll(".shade-seg button").forEach((b) => {
      b.addEventListener("click", () => {
        body.querySelectorAll(".shade-seg button").forEach((x) => x.classList.toggle("active", x === b));
        spec.data.shading = b.dataset.sh;
        renderer.setSlotShading(spec.id, b.dataset.sh);
      });
    });

    body.querySelector(".btn-bl-render").addEventListener("click", () => {
      showRenderLightbox(state.nodesState[spec.id]?.blender_render_url, `Blender 5.2 Render (${spec.id})`);
    });
    body.querySelector(".btn-bl-gui").addEventListener("click", () => {
      if (state.jobId) API.openBlenderGui(state.jobId, spec.id).catch((e) => appendLog({ level: "error", message: e.message }));
    });
    body.querySelector(".btn-bl-focus").addEventListener("click", () => {
      const outEdge = graph.getOutgoing(spec.id, "asset")[0];
      openFocusView("split", spec.id, outEdge?.toNode || state.focusedSimNodeId);
    });

    const runBlender = async () => {
      if (!state.jobId) return;
      const inc = graph.getIncoming(spec.id, "mesh");
      if (!inc.length) {
        appendLog({ level: "warn", message: `[${spec.id}] 请先将上游 03 Tripo/Mesh 节点连入此 Blender 节点。` });
        return;
      }
      btnRun.disabled = true;
      btnRun.textContent = "⏳ Blender 5.2 + CoACD 计算中...";
      el.classList.add("running");
      graph.setNodeFlowActive(spec.id, true);
      try {
        const res = await API.runBlender(state.jobId, spec.id, {
          source_mesh_node_id: inc[0].fromNode,
          axis_mode: body.querySelector(".bl-axis").value,
          target_height: scH.value,
          snap_bottom: body.querySelector(".bl-snap").checked,
          decimate_ratio: scD.value,
          use_coacd: true,
          coacd_threshold: scC.value,
          render_preview: true,
        });
        state.nodesState[spec.id] = res;
        await renderer.loadBlenderNodeAsset(spec.id, res);
        el._refresh(res);
        // AUTO-CASCADE to connected MuJoCo Scene nodes!
        await cascadeFromNode(spec.id);
      } catch (err) {
        appendLog({ level: "error", message: err.message });
      } finally {
        btnRun.disabled = false;
        btnRun.className = "bl-btn orange full btn-run-bl";
        btnRun.textContent = "▶ Run Blender + CoACD";
        el.classList.remove("running");
        graph.setNodeFlowActive(spec.id, false);
      }
    };
    el._runNode = runBlender;
    btnRun.addEventListener("click", runBlender);

    el._refresh = (nst) => {
      if (!nst) return;
      const s = nst.stats || {};
      dot.className = "node-status-dot done";
      btnRun.className = "bl-btn orange full btn-run-bl";
      btnRun.textContent = "▶ Run Blender + CoACD";
      if (nst.label) el.querySelector(".node-title").textContent = `04 · Blender (${nst.label})`;
      if (s.triangles) {
        const sz = (s.size_xyz || []).map((n) => Number(n).toFixed(2)).join("×");
        body.querySelector(".bl-meta").textContent = `${s.triangles} tris · ${s.collision_hulls || 0} hulls · ${sz}m`;
      }
    };
    return el;
  }

  // ===== 05 · MULTI-OBJECT MUJOCO SCENE PREVIEW (3-MODE: THREE.JS | NATIVE OPENGL | OFFICIAL STUDIO) =====
  if (spec.type === "mujoco_sim") {
    const initEng = spec.data.engine || "win";
    const initNw = spec.data.nworld || 16;
    const initDisp = spec.data.displayMode || "three"; // three | native | studio
    spec.data.objProps = spec.data.objProps || {};

    const el = makeNodeShell(
      spec,
      spec.data.title || "05 · MuJoCo 场景预览",
      { port: "assets", dtype: "asset", label: "Objects (多连入)", multi: true },
      { port: "mjcf", dtype: "mjcf", label: "Scene" }
    );
    const body = el.querySelector(".node-body");
    body.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:5px;flex-wrap:wrap;">
        <div class="mini-seg disp-seg" title="按需切换显示模式：轻量 Three.js / 原生 OpenGL 渲染 / 官方 MuJoCo 4.2 Studio">
          <button data-disp="three" class="${initDisp === "three" ? "active" : ""}">轻量 3D</button>
          <button data-disp="native" class="${initDisp === "native" ? "active" : ""}">原生渲染</button>
          <button data-disp="studio" class="${initDisp === "studio" ? "active" : ""}">官方 Studio</button>
        </div>
        <div style="display:flex;align-items:center;gap:4px;">
          <div class="mini-seg eng-seg">
            <button data-eng="win" class="${initEng === "win" ? "active" : ""}">Win 4.2</button>
            <button data-eng="wsl" class="${initEng === "wsl" ? "active" : ""}">WSL2 Warp</button>
          </div>
          <select class="bl-select sel-nw" style="width:74px;height:21px;padding:0 4px;font-size:10.5px;flex-shrink:0;display:${initEng === "wsl" && initDisp === "three" ? "block" : "none"};">
            <option value="1" ${initNw === 1 ? "selected" : ""}>×1</option>
            <option value="16" ${initNw === 16 ? "selected" : ""}>×16 GPU</option>
            <option value="64" ${initNw === 64 ? "selected" : ""}>×64 GPU</option>
          </select>
          <button class="bl-btn xs green btn-sim-start">▶ Live</button>
        </div>
      </div>

      <div class="node-3d-frame">
        <!-- Toolbar for Three.js / Native OpenGL -->
        <div class="node-3d-bar bar-sim-ctrl">
          <div style="display:flex;gap:3px;">
            <button class="bl-btn xs btn-play">⏸</button>
            <button class="bl-btn xs btn-drop" title="Reset Drop">↺</button>
            <button class="bl-btn xs btn-tilt" title="Tilted Drop">↻</button>
            <button class="bl-btn xs btn-push" title="Push Impulse">⚡</button>
          </div>
          <div style="display:flex;gap:3px;align-items:center;">
            <button class="bl-btn xs btn-opt-cf" style="display:none;" title="显示 MuJoCo 原生接触力箭头">力箭头</button>
            <button class="bl-btn xs btn-opt-tr" style="display:none;" title="MuJoCo 原生半透明透视">透视</button>
            <button class="bl-btn xs btn-hull-tog active">Hulls</button>
            <button class="bl-btn xs btn-mj-focus" title="放大到分屏/四视图">⤢</button>
          </div>
        </div>

        <!-- Toolbar for Official MuJoCo Studio -->
        <div class="node-3d-bar bar-studio-ctrl" style="display:none;">
          <span style="font-size:10.5px;color:#a7df91;font-family:var(--font-mono);">Official MuJoCo 4.2 Studio (ImGui + WASM · Hot Reload)</span>
          <div style="display:flex;gap:4px;">
            <button class="bl-btn xs btn-studio-reload" title="重启/刷新官方 Studio">↻ 刷新</button>
            <button class="bl-btn xs btn-studio-pop" title="在新浏览器标签页全屏打开官方 Studio">↗ 新标签</button>
          </div>
        </div>

        <!-- View 1: Lightweight Three.js Slot -->
        <div class="node-3d-slot"></div>

        <!-- View 2: Native MuJoCo OpenGL Live Canvas -->
        <div class="native-gl-wrap" title="左键拖拽旋转原生视角 · Alt+滚轮缩放">
          <canvas class="native-gl-canvas" width="480" height="320"></canvas>
        </div>

        <!-- View 3: Official MuJoCo 4.2 Studio Embedded Iframe -->
        <div class="studio-iframe-wrap">
          <div class="studio-loading">正在启动官方 MuJoCo 4.2 Studio 服务...</div>
          <iframe class="studio-iframe" allow="cross-origin-isolated"></iframe>
        </div>

        <div class="node-3d-bar bottom">
          <span class="node-3d-meta mj-meta">Ready · Click ▶ to simulate</span>
        </div>
      </div>

      <div style="display:flex;align-items:center;justify-content:space-between;">
        <span style="font-size:10.5px;color:var(--text-dim);">接入物体摆位 (<span class="obj-cnt">0</span>)</span>
        <div style="display:flex;gap:4px;">
          <button class="bl-btn xs btn-stack" title="上下堆叠：底座固定 + 上方物体掉落">⇅ 堆叠</button>
          <button class="bl-btn xs btn-spread" title="全部水平排开">⇄ 平铺</button>
        </div>
      </div>
      <div class="obj-table"></div>

      <div class="n-btn-row">
        <button class="bl-btn primary xs btn-rebuild">Rebuild Scene</button>
        <button class="bl-btn xs btn-verify">Verify</button>
        <button class="bl-btn xs btn-viewer">桌面 Viewer</button>
      </div>
      <div class="n-badge-box verify-mini" style="display:none;"></div>
    `;

    // Bottom-right resize grip so user can stretch MuJoCo Studio / Native / 3D node freely!
    const resizeGrip = document.createElement("div");
    resizeGrip.className = "node-resize-grip";
    resizeGrip.title = "拖拽调整节点大小";
    el.appendChild(resizeGrip);

    const slotEl = body.querySelector(".node-3d-slot");
    const nativeWrap = body.querySelector(".native-gl-wrap");
    const nativeCanvas = body.querySelector(".native-gl-canvas");
    const nativeCtx = nativeCanvas.getContext("2d");
    const studioWrap = body.querySelector(".studio-iframe-wrap");
    const studioIframe = body.querySelector(".studio-iframe");
    const studioLoading = body.querySelector(".studio-loading");
    const barSimCtrl = body.querySelector(".bar-sim-ctrl");
    const barStudioCtrl = body.querySelector(".bar-studio-ctrl");

    renderer.registerSlot(spec.id, "physics", slotEl, { shading: "material", showHulls: true });

    const btnStart = body.querySelector(".btn-sim-start");
    const btnPlay = body.querySelector(".btn-play");
    const btnRebuild = body.querySelector(".btn-rebuild");
    const selNw = body.querySelector(".sel-nw");
    const metaSpan = body.querySelector(".mj-meta");
    const objTable = body.querySelector(".obj-table");
    const btnOptCf = body.querySelector(".btn-opt-cf");
    const btnOptTr = body.querySelector(".btn-opt-tr");
    const btnHullTog = body.querySelector(".btn-hull-tog");

    let displayMode = initDisp;
    let nativeOpts = { hulls: true, contact_force: false, transparent: false };
    let studioDirectUrl = "http://127.0.0.1:8811/";

    // Drag resize handle
    let resizing = false, rStartX = 0, rStartY = 0, rStartW = 0, rStartH = 0;
    resizeGrip.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      resizing = true;
      document.body.classList.add("dragging-node");
      rStartX = e.clientX; rStartY = e.clientY;
      const gn = graph.nodes.get(spec.id);
      rStartW = gn ? gn.width : el.offsetWidth;
      const activeBox = displayMode === "studio" ? studioWrap : (displayMode === "native" ? nativeWrap : slotEl);
      rStartH = activeBox.offsetHeight;
      resizeGrip.setPointerCapture(e.pointerId);
    });
    resizeGrip.addEventListener("pointermove", (e) => {
      if (!resizing) return;
      const gn = graph.nodes.get(spec.id);
      const nw = Math.max(340, Math.min(1200, Math.round(rStartW + (e.clientX - rStartX) / graph.zoom)));
      const nh = Math.max(180, Math.min(760, Math.round(rStartH + (e.clientY - rStartY) / graph.zoom)));
      if (gn) gn.width = nw;
      el.style.width = `${nw}px`;
      const activeBox = displayMode === "studio" ? studioWrap : (displayMode === "native" ? nativeWrap : slotEl);
      activeBox.style.height = `${nh}px`;
      graph.redrawEdges();
      graph.drawMinimap();
      renderer.markDirty(3);
    });
    resizeGrip.addEventListener("pointerup", (e) => {
      if (!resizing) return;
      resizing = false;
      document.body.classList.remove("dragging-node");
      try { resizeGrip.releasePointerCapture(e.pointerId); } catch {}
      scheduleSaveGraph();
    });

    // Native OpenGL mouse orbit + Alt+Wheel zoom
    let nOrbiting = false, nLastX = 0, nLastY = 0;
    nativeWrap.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      nOrbiting = true;
      nLastX = e.clientX; nLastY = e.clientY;
      nativeWrap.setPointerCapture(e.pointerId);
    });
    nativeWrap.addEventListener("pointermove", (e) => {
      if (!nOrbiting) return;
      const dx = e.clientX - nLastX;
      const dy = e.clientY - nLastY;
      nLastX = e.clientX; nLastY = e.clientY;
      sendNativeCmd(spec.id, { cmd: "orbit", dx, dy });
    });
    nativeWrap.addEventListener("pointerup", (e) => {
      if (!nOrbiting) return;
      nOrbiting = false;
      try { nativeWrap.releasePointerCapture(e.pointerId); } catch {}
    });
    nativeWrap.addEventListener("wheel", (e) => {
      if (!e.altKey) return;
      e.preventDefault();
      e.stopPropagation();
      sendNativeCmd(spec.id, { cmd: "zoom", factor: e.deltaY > 0 ? 1.12 : 0.89 });
    }, { passive: false });

    const updateSimUi = (entry) => {
      if (!entry) {
        btnStart.textContent = spec.data.engine === "wsl" ? "▶ Start GPU" : "▶ Live";
        btnStart.className = "bl-btn xs green btn-sim-start";
        metaSpan.textContent = "已暂停 · 点 ▶ 开始实时仿真";
        return;
      }
      btnStart.textContent = "■ Stop";
      btnStart.className = "bl-btn xs btn-sim-start";
      btnPlay.textContent = entry.playing ? "⏸" : "▶";
      const s = entry.stats;
      metaSpan.textContent = `t=${s.time.toFixed(2)}s · con=${s.contacts} · ${s.stepMs.toFixed(1)}ms · ×${entry.nworld}`;
    };

    const startNativeStream = () => {
      stopNativeSim(spec.id);
      if (!state.jobId || !state.nodesState[spec.id]?.model_xml_url) {
        appendLog({ level: "warn", message: `[${spec.id}] 请先 Rebuild Scene 生成 model.xml。` });
        return;
      }
      el.classList.add("running");
      graph.setNodeFlowActive(spec.id, true);
      btnStart.textContent = "■ Stop";
      btnStart.className = "bl-btn xs btn-sim-start";
      btnPlay.textContent = "⏸";

      const nEntry = { ws: null, playing: true };
      const ws = openNativeSimSocket(state.jobId, spec.id, 480, 320, {
        onOpen: () => {
          sendNativeCmd(spec.id, { cmd: "opt", ...nativeOpts });
        },
        onFrame: (meta, rgba) => {
          if (nativeCanvas.width !== meta.w || nativeCanvas.height !== meta.h) {
            nativeCanvas.width = meta.w;
            nativeCanvas.height = meta.h;
          }
          nativeCtx.putImageData(new ImageData(rgba, meta.w, meta.h), 0, 0);
          metaSpan.textContent = `t=${meta.sim_time.toFixed(2)}s · con=${meta.contacts} · ${meta.step_ms.toFixed(1)}ms · Native OpenGL`;
        },
        onError: (msg) => appendLog({ level: "error", message: `[Native GL] ${msg}` }),
        onClose: () => {
          if (state.nativeStreams.get(spec.id)?.ws === ws) {
            state.nativeStreams.delete(spec.id);
            el.classList.remove("running");
            graph.setNodeFlowActive(spec.id, false);
            btnStart.textContent = "▶ Native";
            btnStart.className = "bl-btn xs green btn-sim-start";
          }
        },
      });
      nEntry.ws = ws;
      state.nativeStreams.set(spec.id, nEntry);
    };

    const startStudioMode = async () => {
      if (!state.jobId || !state.nodesState[spec.id]?.model_xml_url) {
        appendLog({ level: "warn", message: `[${spec.id}] 请先 Rebuild Scene 生成 model.xml。` });
        return;
      }
      studioLoading.style.display = "flex";
      studioLoading.textContent = `正在启动官方 MuJoCo 4.2 Studio (${spec.data.engine === "wsl" ? "WSL2" : "Win"})...`;
      studioIframe.src = "about:blank";
      try {
        const res = await API.startMujocoStudio(state.jobId, spec.id, spec.data.engine || "win");
        state.activeStudioNodeId = spec.id;
        studioDirectUrl = res.direct_url;
        studioIframe.onload = () => { studioLoading.style.display = "none"; };
        studioIframe.src = res.iframe_url;
        metaSpan.textContent = `Official MuJoCo 4.2 Studio (${res.target.toUpperCase()}) · 拖右下角可调大尺寸`;
        btnStart.textContent = "■ Stop";
        btnStart.className = "bl-btn xs btn-sim-start";
      } catch (err) {
        studioLoading.textContent = `启动失败: ${err.message}`;
        appendLog({ level: "error", message: err.message });
      }
    };

    const setDisplayMode = async (mode, autoLaunch = true) => {
      const prev = displayMode;
      displayMode = mode;
      spec.data.displayMode = mode;
      body.querySelectorAll(".disp-seg button").forEach((b) => b.classList.toggle("active", b.dataset.disp === mode));

      // Stop previous mode's stream cleanly
      if (prev === "three" && mode !== "three") stopNodeSim(spec.id);
      if (prev === "native" && mode !== "native") stopNativeSim(spec.id);
      if (prev === "studio" && mode !== "studio" && state.activeStudioNodeId === spec.id) {
        studioIframe.src = "about:blank";
        state.activeStudioNodeId = null;
        API.stopMujocoStudio().catch(() => {});
      }

      // Toggle visibility of the 3 viewer areas
      slotEl.style.display = mode === "three" ? "block" : "none";
      nativeWrap.classList.toggle("visible", mode === "native");
      studioWrap.classList.toggle("visible", mode === "studio");
      barSimCtrl.style.display = mode === "studio" ? "none" : "flex";
      barStudioCtrl.style.display = mode === "studio" ? "flex" : "none";
      btnOptCf.style.display = mode === "native" ? "inline-flex" : "none";
      btnOptTr.style.display = mode === "native" ? "inline-flex" : "none";
      selNw.style.display = (mode === "three" && spec.data.engine === "wsl") ? "block" : "none";

      // Auto-expand node width cleanly when entering Official Studio (and nudge downstream nodes so nothing overlaps!)
      const gn = graph.nodes.get(spec.id);
      if (gn) {
        const oldW = gn.width;
        if (mode === "studio" && gn.width < 720) {
          spec.data.compactWidth = gn.width;
          gn.width = 780;
          el.style.width = "780px";
        } else if (mode !== "studio" && prev === "studio") {
          gn.width = spec.data.compactWidth || 356;
          el.style.width = `${gn.width}px`;
        }
        const dw = gn.width - oldW;
        if (dw !== 0) {
          for (const outEdge of graph.getOutgoing(spec.id)) {
            const dn = graph.nodes.get(outEdge.toNode);
            if (dn && dn.x >= gn.x + oldW - 20) {
              dn.x += dw;
              dn.el.style.left = `${dn.x}px`;
            }
          }
        }
      }
      graph.redrawEdges();
      graph.drawMinimap();
      renderer.markDirty(4);

      if (autoLaunch) {
        if (mode === "native") startNativeStream();
        else if (mode === "studio") await startStudioMode();
        else if (mode === "three") startNodeSim(spec.id, spec.data.engine || "win", parseInt(selNw.value, 10) || 1, updateSimUi);
      }
      scheduleSaveGraph();
    };

    body.querySelectorAll(".disp-seg button").forEach((b) => {
      b.addEventListener("click", () => setDisplayMode(b.dataset.disp, true));
    });

    body.querySelector(".btn-studio-reload").addEventListener("click", () => startStudioMode());
    body.querySelector(".btn-studio-pop").addEventListener("click", () => window.open(studioDirectUrl, "_blank"));

    const getConnectedObjects = () => {
      const edges = graph.getIncoming(spec.id, "assets");
      return edges.map((e, idx) => {
        const srcId = e.fromNode;
        const blSt = state.nodesState[srcId] || {};
        const saved = spec.data.objProps[srcId] || {
          pos: [idx === 0 ? 0.0 : idx * 0.24, 0.0, 0.24],
          fixed: false, mass: 0.35, friction: 0.85,
        };
        spec.data.objProps[srcId] = saved;
        return {
          source_node_id: srcId,
          label: blSt.label || srcId,
          pos: saved.pos,
          fixed: !!saved.fixed,
          mass: Number(saved.mass ?? 0.35),
          friction: Number(saved.friction ?? 0.85),
          ready: Boolean(blSt.preview_glb_url),
          size_xyz: blSt.stats?.size_xyz || [0.12, 0.12, 0.14],
        };
      });
    };

    const markSceneDirty = () => {
      btnRebuild.className = "bl-btn dirty xs btn-rebuild";
      btnRebuild.textContent = "● 重建场景";
    };

    const renderObjectTable = () => {
      const objs = getConnectedObjects();
      body.querySelector(".obj-cnt").textContent = String(objs.length);
      objTable.innerHTML = "";
      if (objs.length === 0) {
        objTable.innerHTML = `<div style="font-size:10.5px;color:var(--text-muted);text-align:center;padding:6px;">把 1 个或多个 04 Blender 节点连入左上角多输入口</div>`;
        return;
      }
      objs.forEach((o) => {
        const row = document.createElement("div");
        row.className = "obj-item";
        row.innerHTML = `
          <div class="obj-item-top">
            <span>${o.label}</span>
            <label class="check-row" style="font-size:10px;font-weight:400;">
              <input type="checkbox" class="o-fix" ${o.fixed ? "checked" : ""} /> 固定(底座)
            </label>
          </div>
          <div class="obj-item-grid">
            <div><span class="mini-num-lbl">X(m)</span><input class="mini-num-inp o-x" type="number" step="0.02" value="${o.pos[0].toFixed(2)}" /></div>
            <div><span class="mini-num-lbl">Y(m)</span><input class="mini-num-inp o-y" type="number" step="0.02" value="${o.pos[1].toFixed(2)}" /></div>
            <div><span class="mini-num-lbl">Z(m)</span><input class="mini-num-inp o-z" type="number" step="0.02" value="${o.pos[2].toFixed(2)}" /></div>
            <div><span class="mini-num-lbl">质量</span><input class="mini-num-inp o-m" type="number" step="0.05" value="${o.mass.toFixed(2)}" /></div>
            <div><span class="mini-num-lbl">摩擦</span><input class="mini-num-inp o-f" type="number" step="0.05" value="${o.friction.toFixed(2)}" /></div>
          </div>
        `;
        const bind = () => {
          const p = spec.data.objProps[o.source_node_id];
          p.fixed = row.querySelector(".o-fix").checked;
          if (p.fixed && p.pos[2] > 0.05) { p.pos[2] = 0.0; row.querySelector(".o-z").value = "0.00"; }
          p.pos = [parseFloat(row.querySelector(".o-x").value) || 0, parseFloat(row.querySelector(".o-y").value) || 0, parseFloat(row.querySelector(".o-z").value) || 0];
          p.mass = Math.max(0.01, parseFloat(row.querySelector(".o-m").value) || 0.35);
          p.friction = Math.max(0.01, parseFloat(row.querySelector(".o-f").value) || 0.85);
          markSceneDirty();
          scheduleSaveGraph();
        };
        row.querySelectorAll("input").forEach((inp) => inp.addEventListener("change", bind));
        objTable.appendChild(row);
      });
    };

    const rebuildScene = async (restartIfRunning = true) => {
      if (!state.jobId) return;
      renderObjectTable();
      const objs = getConnectedObjects().filter((o) => o.ready);
      if (objs.length === 0) {
        stopNodeSim(spec.id);
        stopNativeSim(spec.id);
        renderer.setPhysicsSlotScene(spec.id, [], 1);
        updateSimUi(null);
        return;
      }
      const wasThreeRunning = state.simStreams.has(spec.id);
      const wasNativeRunning = state.nativeStreams.has(spec.id);
      try {
        const res = await API.buildMujocoScene(state.jobId, spec.id, {
          objects: objs.map((o) => ({
            source_node_id: o.source_node_id, label: o.label, pos: o.pos, fixed: o.fixed, mass: o.mass, friction: o.friction,
          })),
        });
        state.nodesState[spec.id] = res;
        btnRebuild.className = "bl-btn primary xs btn-rebuild";
        btnRebuild.textContent = "Rebuild Scene";
        const bodies = res.manifest?.bodies || [];
        const nw = spec.data.engine === "wsl" ? parseInt(selNw.value, 10) || 16 : 1;
        renderer.setPhysicsSlotScene(spec.id, bodies, wasThreeRunning ? nw : 1);

        if (displayMode === "three" && wasThreeRunning && restartIfRunning) {
          startNodeSim(spec.id, spec.data.engine || "win", nw, updateSimUi);
        } else if (displayMode === "native" && wasNativeRunning && restartIfRunning) {
          startNativeStream();
        }
        // Note: Official Studio has hot_reload='model', so editing model.xml auto-reloads inside Studio!
      } catch (err) {
        appendLog({ level: "error", message: err.message });
      }
    };

    el._onInputsChanged = async (autoBuild = true) => {
      renderObjectTable();
      if (autoBuild) await rebuildScene(true);
    };

    body.querySelector(".btn-stack").addEventListener("click", async () => {
      const objs = getConnectedObjects();
      if (objs.length < 2) { appendLog({ level: "info", message: "连入 2 个以上物体后即可一键堆叠测试！" }); return; }
      let curZ = 0.0;
      const ordered = [...objs].sort((a, b) => (b.label.toLowerCase().includes("table") ? 1 : 0) - (a.label.toLowerCase().includes("table") ? 1 : 0));
      ordered.forEach((o, i) => {
        const p = spec.data.objProps[o.source_node_id];
        if (i === 0) {
          p.fixed = true; p.pos = [0.0, 0.0, 0.0];
          curZ = (o.size_xyz?.[2] || 0.14) + 0.14;
        } else {
          p.fixed = false; p.pos = [0.0, 0.0, Number(curZ.toFixed(2))];
          curZ += (o.size_xyz?.[2] || 0.14) + 0.12;
        }
      });
      renderObjectTable();
      await rebuildScene(true);
      if (displayMode === "three" && !state.simStreams.has(spec.id)) {
        startNodeSim(spec.id, spec.data.engine || "win", parseInt(selNw.value, 10) || 1, updateSimUi);
      }
      scheduleSaveGraph();
    });

    body.querySelector(".btn-spread").addEventListener("click", async () => {
      const objs = getConnectedObjects();
      const spacing = 0.24;
      objs.forEach((o, i) => {
        const p = spec.data.objProps[o.source_node_id];
        p.fixed = false;
        p.pos = [Number(((i - (objs.length - 1) * 0.5) * spacing).toFixed(2)), 0.0, 0.24];
      });
      renderObjectTable();
      await rebuildScene(true);
      scheduleSaveGraph();
    });

    btnStart.addEventListener("click", () => {
      if (displayMode === "studio") {
        if (state.activeStudioNodeId === spec.id) {
          studioIframe.src = "about:blank";
          state.activeStudioNodeId = null;
          API.stopMujocoStudio().catch(() => {});
          btnStart.textContent = "▶ Studio";
          btnStart.className = "bl-btn xs green btn-sim-start";
        } else {
          startStudioMode();
        }
        return;
      }
      if (displayMode === "native") {
        if (state.nativeStreams.has(spec.id)) stopNativeSim(spec.id);
        else startNativeStream();
        return;
      }
      if (state.simStreams.has(spec.id)) {
        stopNodeSim(spec.id);
        updateSimUi(null);
      } else {
        startNodeSim(spec.id, spec.data.engine || "win", parseInt(selNw.value, 10) || 16, updateSimUi);
      }
    });

    body.querySelectorAll(".eng-seg button").forEach((b) => {
      b.addEventListener("click", () => {
        body.querySelectorAll(".eng-seg button").forEach((x) => x.classList.toggle("active", x === b));
        spec.data.engine = b.dataset.eng;
        selNw.style.display = (displayMode === "three" && b.dataset.eng === "wsl") ? "block" : "none";
        if (displayMode === "three" && state.simStreams.has(spec.id)) {
          startNodeSim(spec.id, spec.data.engine, parseInt(selNw.value, 10) || 16, updateSimUi);
        } else if (displayMode === "studio" && state.activeStudioNodeId === spec.id) {
          startStudioMode();
        }
        scheduleSaveGraph();
      });
    });

    selNw.addEventListener("change", () => {
      spec.data.nworld = parseInt(selNw.value, 10) || 16;
      if (displayMode === "three" && state.simStreams.has(spec.id)) {
        startNodeSim(spec.id, "wsl", spec.data.nworld, updateSimUi);
      }
      scheduleSaveGraph();
    });

    btnPlay.addEventListener("click", () => {
      if (displayMode === "native") {
        const s = state.nativeStreams.get(spec.id);
        if (!s) { startNativeStream(); return; }
        s.playing = !s.playing;
        sendNativeCmd(spec.id, { cmd: s.playing ? "play" : "pause" });
        btnPlay.textContent = s.playing ? "⏸" : "▶";
        return;
      }
      const s = state.simStreams.get(spec.id);
      if (!s) { startNodeSim(spec.id, spec.data.engine || "win", parseInt(selNw.value, 10) || 1, updateSimUi); return; }
      s.playing = !s.playing;
      sendNodeSimCmd(spec.id, { cmd: s.playing ? "play" : "pause" });
      updateSimUi(s);
    });
    body.querySelector(".btn-drop").addEventListener("click", () => {
      if (displayMode === "native") sendNativeCmd(spec.id, { cmd: "reset", random_tilt: false });
      else sendNodeSimCmd(spec.id, { cmd: "reset", random_tilt: false });
    });
    body.querySelector(".btn-tilt").addEventListener("click", () => {
      if (displayMode === "native") sendNativeCmd(spec.id, { cmd: "reset", random_tilt: true });
      else sendNodeSimCmd(spec.id, { cmd: "reset", random_tilt: true });
    });
    body.querySelector(".btn-push").addEventListener("click", () => {
      if (displayMode === "native") sendNativeCmd(spec.id, { cmd: "impulse" });
      else sendNodeSimCmd(spec.id, { cmd: "impulse" });
    });

    btnHullTog.addEventListener("click", () => {
      nativeOpts.hulls = !nativeOpts.hulls;
      btnHullTog.classList.toggle("active", nativeOpts.hulls);
      if (displayMode === "native") sendNativeCmd(spec.id, { cmd: "opt", hulls: nativeOpts.hulls });
      else renderer.setSlotHulls(spec.id, nativeOpts.hulls);
    });
    btnOptCf.addEventListener("click", () => {
      nativeOpts.contact_force = !nativeOpts.contact_force;
      btnOptCf.classList.toggle("active", nativeOpts.contact_force);
      sendNativeCmd(spec.id, { cmd: "opt", contact_force: nativeOpts.contact_force });
    });
    btnOptTr.addEventListener("click", () => {
      nativeOpts.transparent = !nativeOpts.transparent;
      btnOptTr.classList.toggle("active", nativeOpts.transparent);
      sendNativeCmd(spec.id, { cmd: "opt", transparent: nativeOpts.transparent });
    });

    body.querySelector(".btn-mj-focus").addEventListener("click", () => {
      if (displayMode !== "three") setDisplayMode("three", true);
      else if (!state.simStreams.has(spec.id)) startNodeSim(spec.id, spec.data.engine || "win", parseInt(selNw.value, 10) || 16, updateSimUi);
      const firstIn = graph.getIncoming(spec.id, "assets")[0]?.fromNode || null;
      openFocusView("split", firstIn, spec.id);
    });

    btnRebuild.addEventListener("click", () => rebuildScene(true));

    body.querySelector(".btn-verify").addEventListener("click", async () => {
      if (!state.jobId) return;
      const target = spec.data.engine === "wsl" ? "wsl" : "win";
      const box = body.querySelector(".verify-mini");
      box.style.display = "block";
      box.className = "n-badge-box verify-mini";
      box.textContent = target === "wsl" ? "WSL2 Warp ×64 压测中..." : "Win 4.2 掉落校验中...";
      try {
        const { result, state: nst } = await API.verifyMujoco(state.jobId, spec.id, target, 64);
        state.nodesState[spec.id] = nst;
        box.className = `n-badge-box verify-mini ${result.ok ? "ok" : "err"}`;
        box.textContent = target === "wsl"
          ? `WSL2 ×${result.nworld} (${result.body_count} obj) ${result.ok ? "PASS" : "FAIL"} · NaN=${result.nan_worlds} · ${result.effective_steps_per_sec} st/s`
          : `WIN 4.2 (${result.body_count} obj) ${result.ok ? "PASS" : "FAIL"} · ${result.steps_per_sec} st/s · pen=${result.max_penetration_mm}mm`;
      } catch (err) {
        box.className = "n-badge-box verify-mini err";
        box.textContent = err.message;
      }
    });

    body.querySelector(".btn-viewer").addEventListener("click", () => {
      if (state.jobId) API.openMujocoViewer(state.jobId, spec.id, spec.data.engine || "win").catch((e) => appendLog({ level: "error", message: e.message }));
    });

    el._autostart = () => {
      const mjSt = state.nodesState[spec.id];
      renderObjectTable();
      if (mjSt?.manifest?.bodies) renderer.setPhysicsSlotScene(spec.id, mjSt.manifest.bodies, 1);
      if (displayMode !== "three") {
        setDisplayMode(displayMode, true);
      } else if (spec.data.autostart && mjSt?.model_xml_url && !state.simStreams.has(spec.id)) {
        startNodeSim(spec.id, spec.data.engine || "win", parseInt(selNw.value, 10) || 1, updateSimUi);
      }
    };

    el._refresh = (nst) => {
      renderObjectTable();
      if (nst?.manifest?.bodies && !state.simStreams.has(spec.id)) {
        renderer.setPhysicsSlotScene(spec.id, nst.manifest.bodies, 1);
      }
    };
    return el;
  }

  // ===== 06 · DUAL-SIDE EXPORT =====
  const el = makeNodeShell(
    spec,
    spec.data.title || "06 · 双侧导出",
    { port: "mjcf", dtype: "mjcf", label: "Scene" },
    null
  );
  const body = el.querySelector(".node-body");
  body.innerHTML = `
    <label class="check-row"><input type="checkbox" class="ex-win" checked /> Windows 资产库</label>
    <input class="bl-input ex-win-p" value="${state.env?.default_win_export_root || "./workspace/exports"}" />
    <label class="check-row"><input type="checkbox" class="ex-wsl" checked /> WSL2 ext4 资产库 (高速 IO)</label>
    <input class="bl-input ex-wsl-p" value="${state.env?.default_wsl_export_root || "~/mujoco_assets"}" />
    <label class="check-row"><input type="checkbox" class="ex-ver" checked /> 导出后自动在 WSL2 编译校验</label>
    <div class="n-btn-row">
      <button class="bl-btn orange xs btn-export">导出选中目标</button>
      <button class="bl-btn xs btn-zip">下载 ZIP</button>
    </div>
    <div class="n-badge-box ex-out">连入 05 MuJoCo 节点即可整包导出</div>
  `;

  body.querySelector(".btn-export").addEventListener("click", async () => {
    const inc = graph.getIncoming(spec.id, "mjcf");
    if (!inc.length) { appendLog({ level: "warn", message: "请先连入 05 MuJoCo 场景节点。" }); return; }
    const box = body.querySelector(".ex-out");
    box.textContent = "导出并校验中...";
    el.classList.add("running");
    try {
      const res = await API.exportScene(state.jobId, spec.id, {
        source_mujoco_node_id: inc[0].fromNode,
        to_windows: body.querySelector(".ex-win").checked,
        to_wsl: body.querySelector(".ex-wsl").checked,
        win_root: body.querySelector(".ex-win-p").value.trim() || null,
        wsl_root: body.querySelector(".ex-wsl-p").value.trim() || null,
        verify_wsl: body.querySelector(".ex-ver").checked,
      });
      box.className = `n-badge-box ex-out ${res.results.every((r) => r.ok) ? "ok" : "err"}`;
      box.textContent = res.results.map((r) => `[${r.target.toUpperCase()}] ${r.ok ? "OK" : "ERR"} ${r.path}`).join("\n");
      el.querySelector(".node-status-dot").className = "node-status-dot done";
    } catch (err) {
      box.className = "n-badge-box ex-out err";
      box.textContent = err.message;
    } finally {
      el.classList.remove("running");
    }
  });

  body.querySelector(".btn-zip").addEventListener("click", () => {
    const inc = graph.getIncoming(spec.id, "mjcf");
    if (!inc.length) { appendLog({ level: "warn", message: "请先连入 05 MuJoCo 场景节点。" }); return; }
    window.open(API.zipUrl(state.jobId, inc[0].fromNode), "_blank");
  });

  el._refresh = () => {};
  return el;
}

function addNodeToGraph(spec) {
  const el = buildNodeElement(spec);
  const node = graph.registerNode(spec, el);
  el._refresh?.(state.nodesState[spec.id]);
  return node;
}

async function loadProjectSnapshot(snapshot) {
  for (const nid of Array.from(state.simStreams.keys())) stopNodeSim(nid);
  renderer.clearAllTemplates();
  state.focusedSimNodeId = null;
  state.focusedPreviewNodeId = null;
  state.jobId = snapshot.meta.job_id;
  state.nodesState = snapshot.nodes || {};

  // Preload all persisted Blender node 3D templates
  for (const [nid, nst] of Object.entries(state.nodesState)) {
    if (nst?.kind === "blender" && nst.preview_glb_url) {
      await renderer.loadBlenderNodeAsset(nid, nst);
    }
  }

  const gSpec = snapshot.graph || defaultGraphSpec();
  graph.clear();
  for (const n of gSpec.nodes || []) addNodeToGraph(n);
  for (const e of gSpec.edges || []) graph.addEdge(e.fromNode, e.fromPort, e.toNode, e.toPort, e.dtype, false);

  // Sync upstream prompt labels & object tables
  for (const n of graph.nodes.values()) {
    n.el._syncUpstreamPrompt?.();
    n.el._autostart?.();
  }

  if (typeof gSpec.tx === "number" && typeof gSpec.zoom === "number") {
    graph.tx = gSpec.tx; graph.ty = gSpec.ty; graph.zoom = gSpec.zoom;
    graph._applyTransform();
    requestAnimationFrame(() => graph.redrawEdges());
  } else {
    requestAnimationFrame(() => graph.fitView(36));
  }
  await refreshJobSelector();
}

// ---------- 1-Click "+ Add Object" Multi-Object Branch Spawner ----------
let extraBranchCount = 1;
$("#btn-add-object").addEventListener("click", async () => {
  if (!state.jobId) return;
  extraBranchCount += 1;
  const presets = ["mini_stool", "u_bracket", "ceramic_mug"];
  const preset = presets[(extraBranchCount - 2) % presets.length];
  const labels = { mini_stool: "小桌子", u_bracket: "U型支架", ceramic_mug: "陶瓷杯" };

  // Find bottom-most Y among existing blender nodes
  let maxY = 40;
  let mjNodeId = null;
  for (const n of graph.nodes.values()) {
    if (n.type === "blender_process") maxY = Math.max(maxY, n.y + (n.el.offsetHeight || 485) + 32);
    if (n.type === "mujoco_sim" && !mjNodeId) mjNodeId = n.id;
  }

  const tripoId = `n_tripo_${extraBranchCount}`;
  const blId = `n_bl_${extraBranchCount}`;

  addNodeToGraph({
    id: tripoId, type: "tripo_mesh", x: 658, y: maxY + 45, width: 252,
    data: { title: `03 · Tripo (${labels[preset]})`, mode: "demo_preset", preset },
  });
  addNodeToGraph({
    id: blId, type: "blender_process", x: 955, y: maxY, width: 336,
    data: { title: `04 · Blender (${labels[preset]})`, shading: "material" },
  });

  graph.addEdge(tripoId, "mesh", blId, "mesh", "mesh", false);
  if (mjNodeId) {
    graph.addEdge(blId, "asset", mjNodeId, "assets", "asset", false);
  }
  graph.fitView(36);
  scheduleSaveGraph();

  // Auto-generate the new object and cascade right into the shared MuJoCo Scene!
  appendLog({ level: "info", message: `[Multi-Object] Added branch '${labels[preset]}' -> wired into ${mjNodeId || "canvas"}. Running...` });
  await graph.nodes.get(tripoId)?.el._runNode?.();
});

// ---------- API Keys Modal ----------
function updateKeyPills(sec) {
  state.secrets = sec;
  const pDs = $("#pill-ds");
  pDs.textContent = sec.llm_api_key_set ? "DS ✓" : "DS 未配";
  pDs.className = `env-pill ${sec.llm_api_key_set ? "ok" : "warn"}`;

  const pTr = $("#pill-tripo");
  pTr.textContent = sec.tripo_api_key_set ? "Tripo ✓" : "Tripo 未配";
  pTr.className = `env-pill ${sec.tripo_api_key_set ? "ok" : "warn"}`;
}

async function openSecretsModal() {
  renderer.setSuspended(true);
  const sec = await API.getSecrets();
  $("#sec-llm-key").value = sec.llm_api_key || "";
  $("#sec-llm-url").value = sec.llm_base_url || "";
  $("#sec-llm-model").value = sec.llm_model || "";
  $("#st-llm").textContent = sec.llm_api_key_set ? "已配置 ✓" : "未配置";
  $("#st-llm").className = `env-pill ${sec.llm_api_key_set ? "ok" : "warn"}`;

  $("#sec-tripo-key").value = sec.tripo_api_key || "";
  $("#sec-tripo-url").value = sec.tripo_base_url || "";
  $("#sec-tripo-model").value = sec.tripo_model || "";
  $("#st-tripo").textContent = sec.tripo_api_key_set ? "已配置 ✓" : "未配置";
  $("#st-tripo").className = `env-pill ${sec.tripo_api_key_set ? "ok" : "warn"}`;

  $("#sec-diffusers").value = sec.local_diffusers_model || "";
  $("#sec-comfy-url").value = sec.local_comfy_url || "";
  $("#sec-comfy-ckpt").value = sec.local_comfy_ckpt || "";
  $("#sec-oai-url").value = sec.local_openai_img_url || "";
  $("#sec-oai-model").value = sec.local_openai_img_model || "";

  $("#modal-backdrop").classList.add("visible");
}

function closeSecretsModal() {
  $("#modal-backdrop").classList.remove("visible");
  renderer.setSuspended(false);
}

$("#btn-api-keys").addEventListener("click", openSecretsModal);
$("#btn-close-modal").addEventListener("click", closeSecretsModal);
$("#btn-cancel-modal").addEventListener("click", closeSecretsModal);
$("#btn-save-modal").addEventListener("click", async () => {
  const saved = await API.saveSecrets({
    llm_api_key: $("#sec-llm-key").value,
    llm_base_url: $("#sec-llm-url").value,
    llm_model: $("#sec-llm-model").value,
    tripo_api_key: $("#sec-tripo-key").value,
    tripo_base_url: $("#sec-tripo-url").value,
    tripo_model: $("#sec-tripo-model").value,
    local_diffusers_model: $("#sec-diffusers").value,
    local_comfy_url: $("#sec-comfy-url").value,
    local_comfy_ckpt: $("#sec-comfy-ckpt").value,
    local_openai_img_url: $("#sec-oai-url").value,
    local_openai_img_model: $("#sec-oai-model").value,
  });
  updateKeyPills(saved);
  closeSecretsModal();
});

// ---------- Focus Mode & Lightbox ----------
function setViewMode(mode) {
  state.viewMode = mode;
  $$("#mode-switch .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("#canvas-layer").classList.toggle("hidden", mode !== "canvas");
  $("#focus-layer").classList.toggle("visible", mode === "focus");
  renderer.setViewMode(mode);
  if (mode === "canvas") requestAnimationFrame(() => graph.redrawEdges());
}

function openFocusView(layout = "split", previewNodeId = null, simNodeId = null) {
  let pId = previewNodeId;
  let mId = simNodeId || state.focusedSimNodeId;
  for (const [id, n] of graph.nodes) {
    if (!pId && n.type === "blender_process") pId = id;
    if (!mId && n.type === "mujoco_sim") mId = id;
  }
  state.focusedPreviewNodeId = pId;
  state.focusedSimNodeId = mId;
  const mn = mId ? graph.nodes.get(mId) : null;
  const label = mn?.data?.engine === "wsl" ? `WSL2 WARP ×${mn.data.nworld || 16}` : "WIN 4.2";
  renderer.setFocusTargets(pId, mId, label);
  renderer.setFocusLayout(layout);
  $$("#focus-layout-switch .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.layout === layout));
  setViewMode("focus");
}

$$("#mode-switch .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    if (b.dataset.mode === "focus") openFocusView(renderer.focusLayout, state.focusedPreviewNodeId, state.focusedSimNodeId);
    else setViewMode("canvas");
  });
});
$("#btn-back-canvas").addEventListener("click", () => setViewMode("canvas"));
$$("#focus-layout-switch .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    $$("#focus-layout-switch .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
    renderer.setFocusLayout(b.dataset.layout);
    $("#focus-sync-wrap").style.display = b.dataset.layout === "split" ? "flex" : "none";
  });
});
$("#chk-focus-sync").addEventListener("change", (e) => renderer.setFocusSyncCam(e.target.checked));
$$("#focus-shading-switch .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    $$("#focus-shading-switch .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
    renderer.setFocusShading(b.dataset.shading);
  });
});
$("#btn-focus-reset-cam").addEventListener("click", () => renderer.resetFocusCamera());
$("#ft-play").addEventListener("click", () => {
  const s = state.simStreams.get(state.focusedSimNodeId);
  if (!s) return;
  s.playing = !s.playing;
  sendNodeSimCmd(state.focusedSimNodeId, { cmd: s.playing ? "play" : "pause" });
  $("#ft-play").textContent = s.playing ? "⏸ Pause" : "▶ Play";
});
$("#ft-step").addEventListener("click", () => sendNodeSimCmd(state.focusedSimNodeId, { cmd: "step" }));
$("#ft-drop").addEventListener("click", () => sendNodeSimCmd(state.focusedSimNodeId, { cmd: "reset", random_tilt: false }));
$("#ft-tilt").addEventListener("click", () => sendNodeSimCmd(state.focusedSimNodeId, { cmd: "reset", random_tilt: true }));
$("#ft-push").addEventListener("click", () => sendNodeSimCmd(state.focusedSimNodeId, { cmd: "impulse" }));

function showRenderLightbox(url, label) {
  if (!url) { appendLog({ level: "warn", message: `${label} not available yet.` }); return; }
  renderer.setSuspended(true);
  $("#render-overlay-img").src = `${url}?t=${Date.now()}`;
  $("#render-overlay-label").textContent = label;
  $("#render-overlay").classList.add("visible");
}
$("#btn-close-render").addEventListener("click", () => {
  $("#render-overlay").classList.remove("visible");
  renderer.setSuspended(false);
});

// ---------- Add Node Context Menu ----------
const ctxMenu = $("#ctx-menu");
function openCtxMenu(x, y) {
  state.ctxPos = graph.screenToWorld(x, y);
  ctxMenu.style.left = `${Math.min(x, window.innerWidth - 235)}px`;
  ctxMenu.style.top = `${Math.min(y, window.innerHeight - 235)}px`;
  ctxMenu.classList.add("visible");
}
function closeCtxMenu() { ctxMenu.classList.remove("visible"); }
$("#canvas-layer").addEventListener("contextmenu", (e) => {
  if (e.target.closest(".bl-node")) return;
  e.preventDefault();
  openCtxMenu(e.clientX, e.clientY);
});
$("#btn-add-node").addEventListener("click", (e) => {
  const r = e.currentTarget.getBoundingClientRect();
  openCtxMenu(r.left, r.bottom + 4);
});
window.addEventListener("pointerdown", (e) => {
  if (!e.target.closest("#ctx-menu") && !e.target.closest("#btn-add-node")) closeCtxMenu();
});

ctxMenu.querySelectorAll(".ctx-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    const type = btn.dataset.add;
    state.nodeCounter += 1;
    const id = `n_${type}_${state.nodeCounter}`;
    const widths = { prompt_opt: 270, image_gen: 278, tripo_mesh: 252, blender_process: 336, mujoco_sim: 356, dual_export: 272 };
    addNodeToGraph({
      id, type,
      x: Math.round(state.ctxPos.x), y: Math.round(state.ctxPos.y),
      width: widths[type] || 280,
      data: type === "mujoco_sim" ? { engine: "win", nworld: 1, autostart: false, objProps: {} } : {},
    });
    graph.selectNode(id);
    scheduleSaveGraph();
    closeCtxMenu();
  });
});

$("#btn-fit-view").addEventListener("click", () => graph.fitView(36));

// ---------- Global Clipboard Ctrl+V Paste -> Active Image Node ----------
window.addEventListener("paste", (e) => {
  if (!state.jobId) return;
  for (const item of e.clipboardData?.items || []) {
    if (item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (!file) continue;
      let targetImgId = state.activeImageNodeId;
      if (!graph.nodes.has(targetImgId)) {
        for (const [id, n] of graph.nodes) {
          if (n.type === "image_gen") { targetImgId = id; break; }
        }
      }
      if (!targetImgId) return;
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          const res = await API.pasteImage(state.jobId, targetImgId, reader.result, file.name || "banana.png", true);
          state.nodesState[targetImgId] = res;
          graph.nodes.get(targetImgId)?.el._refresh?.(res);
        } catch (err) {
          appendLog({ level: "error", message: `Paste failed: ${err.message}` });
        }
      };
      reader.readAsDataURL(file);
      break;
    }
  }
});

// ---------- Keyboard Shortcuts ----------
window.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
  if (e.shiftKey && (e.key === "A" || e.key === "a") && state.viewMode === "canvas") {
    e.preventDefault();
    openCtxMenu(window.innerWidth * 0.45, window.innerHeight * 0.35);
  } else if (e.key === "Home") {
    if (state.viewMode === "canvas") graph.fitView(36);
    else renderer.resetFocusCamera();
  } else if ((e.key === "Delete" || e.key === "Backspace") && state.viewMode === "canvas" && graph.selectedNodeId) {
    graph.removeNode(graph.selectedNodeId);
  } else if (e.ctrlKey && e.altKey && (e.key === "q" || e.key === "Q")) {
    e.preventDefault();
    if (state.viewMode === "canvas") openFocusView("quad", state.focusedPreviewNodeId, state.focusedSimNodeId);
    else renderer.setFocusLayout(renderer.focusLayout === "quad" ? "split" : "quad");
  } else if (e.key === "Escape") {
    closeCtxMenu();
    if ($("#modal-backdrop").classList.contains("visible")) closeSecretsModal();
    else if ($("#render-overlay").classList.contains("visible")) {
      $("#render-overlay").classList.remove("visible");
      renderer.setSuspended(false);
    } else if (state.viewMode === "focus") setViewMode("canvas");
  }
});

// ---------- Project Selector ----------
async function refreshJobSelector() {
  const { jobs } = await API.listJobs();
  const sel = $("#job-select");
  sel.innerHTML = "";
  for (const j of jobs.filter((x) => (x.version || 1) >= 2)) {
    const opt = document.createElement("option");
    opt.value = j.job_id;
    opt.textContent = j.name;
    if (j.job_id === state.jobId) opt.selected = true;
    sel.appendChild(opt);
  }
}

$("#job-select").addEventListener("change", async (e) => {
  if (!e.target.value || e.target.value === state.jobId) return;
  const snap = await API.getJob(e.target.value);
  await loadProjectSnapshot(snap);
});

$("#btn-new-job").addEventListener("click", async () => {
  const name = prompt("New Project Name:", "Table & Mug Scene");
  if (!name) return;
  const snap = await API.createJob(name);
  await loadProjectSnapshot(snap);
});

// ---------- Boot ----------
async function boot() {
  connectEventSocket(async (ev) => {
    if (ev.type === "log") {
      appendLog(ev);
    } else if (ev.type === "node_progress" && ev.job_id === state.jobId) {
      graph.nodes.get(ev.node_id)?.el._setProgress?.(ev.progress, ev.message);
    } else if (ev.type === "node_updated" && ev.job_id === state.jobId) {
      state.nodesState[ev.node_id] = ev.state;
      graph.nodes.get(ev.node_id)?.el._refresh?.(ev.state);
    }
  });

  try {
    const env = await API.getEnv();
    state.env = env;
    updateKeyPills(env.secrets || {});

    const pBl = $("#pill-blender");
    pBl.textContent = env.blender_available ? "BL 5.2 ✓" : "Fallback";
    pBl.classList.toggle("ok", env.blender_available);
    const pWin = $("#pill-win");
    pWin.textContent = env.win_mujoco_available ? "Win 4.2 ✓" : "Win ✗";
    pWin.classList.toggle("ok", env.win_mujoco_available);
    const pWsl = $("#pill-wsl");
    pWsl.textContent = env.wsl_available ? "WSL Warp ✓" : "WSL ✗";
    pWsl.classList.toggle("ok", env.wsl_available);

    const snap = await API.bootstrapDemo();
    await loadProjectSnapshot(snap);
    appendLog({ level: "ok", message: "v2 Multi-Object DAG Studio ready! Click '+ Add Object' to stack a second object into the MuJoCo scene." });
  } catch (err) {
    appendLog({ level: "error", message: `Boot error: ${err.message}` });
  }
}

boot();
