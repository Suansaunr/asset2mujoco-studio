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
  dagRunning: false,
  fetchedLlmModels: [],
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
      { id: "n_prompt_1", type: "prompt_opt", x: 20, y: 110, width: 326, data: { title: "01 · 提示词优化 / 场景拆解" } },
      { id: "n_img_1", type: "image_gen", x: 392, y: 80, width: 332, data: { title: "02 · 文生图 & 图生图", mode: "cloud_api" } },
      { id: "n_tripo_1", type: "tripo_mesh", x: 770, y: 115, width: 296, data: { title: "03 · Tripo 3D", mode: "demo_preset", preset: "ceramic_mug" } },
      { id: "n_bl_1", type: "blender_process", x: 1112, y: 40, width: 356, data: { title: "04 · Blender 5.2 (杯子)", shading: "material" } },
      { id: "n_mj_1", type: "mujoco_sim", x: 1516, y: 18, width: 382, data: { title: "05 · MuJoCo 场景预览", engine: "win", nworld: 1, autostart: true, objProps: {} } },
      { id: "n_exp_1", type: "dual_export", x: 1948, y: 140, width: 300, data: { title: "06 · 双侧导出" } },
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

// ---------- Node Shell (Supports Single or Multi Input Sockets + Live DAG Status Chip) ----------
function makeNodeShell(spec, title, inSocks, outSock) {
  const el = document.createElement("div");
  el.className = "bl-node";
  el.dataset.id = spec.id;
  el.dataset.type = spec.type;

  const inList = Array.isArray(inSocks) ? inSocks : inSocks ? [inSocks] : [];
  const inHtml = inList.length
    ? `<div class="sockets-col">${inList
        .map(
          (s) =>
            `<div class="socket-wrap"><span class="socket-dot in ${s.multi ? "multi" : ""}" data-port="${s.port}" data-dtype="${s.dtype}" title="输入端口: ${s.label}（双击断开）"></span><span>${s.label}</span></div>`
        )
        .join("")}</div>`
    : `<div></div>`;
  const outHtml = outSock
    ? `<div class="socket-wrap"><span>${outSock.label}</span><span class="socket-dot out" data-port="${outSock.port}" data-dtype="${outSock.dtype}" title="拖拽连线: ${outSock.label}"></span></div>`
    : `<div></div>`;

  el.innerHTML = `
    <div class="node-header">
      <div class="node-hdr-left">
        <span class="node-status-dot"></span>
        <span class="node-title">${title}</span>
      </div>
      <div class="node-hdr-actions">
        <span class="dag-chip"></span>
        <button class="node-icon-btn btn-collapse" title="收起 / 展开">▾</button>
        <button class="node-icon-btn btn-del" title="删除节点">×</button>
      </div>
    </div>
    <div class="node-sockets">${inHtml}${outHtml}</div>
    <div class="node-body"></div>
  `;

  el._setDagStatus = (status, pool, elapsedMs, detail) => {
    const chip = el.querySelector(".dag-chip");
    const dot = el.querySelector(".node-status-dot");
    el.classList.remove("running", "dag-cached", "dag-failed");
    if (!status) {
      chip.className = "dag-chip";
      chip.textContent = "";
      return;
    }
    const poolTag = pool ? `[${pool.toUpperCase()}] ` : "";
    const secStr = typeof elapsedMs === "number" ? ` ${(elapsedMs / 1000).toFixed(1)}s` : "";
    chip.className = `dag-chip visible ${status}`;
    chip.title = detail || "";
    if (status === "queued") {
      chip.textContent = `${poolTag}排队中`;
      dot.className = "node-status-dot dirty";
    } else if (status === "running") {
      chip.textContent = `${poolTag}运行中`;
      el.classList.add("running");
      dot.className = "node-status-dot live";
    } else if (status === "cached") {
      chip.textContent = `⚡ 缓存命中`;
      el.classList.add("dag-cached");
      dot.className = "node-status-dot done";
    } else if (status === "done") {
      chip.textContent = `${poolTag}✓${secStr}`;
      dot.className = "node-status-dot done";
    } else if (status === "failed") {
      chip.textContent = `✗ 失败`;
      el.classList.add("dag-failed");
      dot.className = "node-status-dot";
    } else {
      chip.textContent = `跳过`;
    }
  };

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

  // ===== 01 · PROMPT OPTIMIZER & MULTI-OBJECT SCENE DECOMPOSER =====
  if (spec.type === "prompt_opt") {
    const initMode = st.mode || spec.data.mode || "single";
    const el = makeNodeShell(spec, spec.data.title || "01 · 提示词优化 / 场景拆解", null, { port: "prompt", dtype: "prompt", label: "Prompt" });
    const body = el.querySelector(".node-body");
    body.innerHTML = `
      <div class="segmented p-mode-seg" style="width:100%;">
        <button class="seg-btn ${initMode === "single" ? "active" : ""}" data-pm="single" style="flex:1;">单物体优化</button>
        <button class="seg-btn ${initMode === "scene" ? "active" : ""}" data-pm="scene" style="flex:1;">场景拆解 (并发)</button>
      </div>

      <div class="n-row">
        <span class="n-label">当前模型</span>
        <select class="bl-select sel-p-model" title="可直接切换当前厂商的对话/推理模型"></select>
      </div>

      <!-- Single-Object Mode -->
      <div class="p-single-wrap" style="display:${initMode === "single" ? "flex" : "none"};flex-direction:column;gap:7px;">
        <input class="bl-input inp-idea" placeholder="输入中文想法，如：橙白釉面陶瓷马克杯，带C形把手..." value="${(st.idea || "").replace(/"/g, "&quot;")}" />
        <div style="display:flex;gap:12px;">
          <label class="check-row"><input type="checkbox" class="chk-mv" ${st.multiview ? "checked" : ""} /> 4 视图</label>
          <label class="check-row"><input type="checkbox" class="chk-alpha" checked /> 透明/白底</label>
        </div>
        <button class="bl-btn orange full btn-opt">✨ AI 优化提示词 (Qwen / DS)</button>
        <textarea class="bl-textarea txt-pos" placeholder="优化后的英文 Positive Prompt（可直接编辑）...">${st.positive_prompt || ""}</textarea>
        <input class="bl-input inp-neg" placeholder="Negative Prompt..." value="${(st.negative_prompt || "").replace(/"/g, "&quot;")}" />
      </div>

      <!-- Scene Multi-Object Decompose & Fan-Out Mode -->
      <div class="p-scene-wrap" style="display:${initMode === "scene" ? "flex" : "none"};flex-direction:column;gap:7px;">
        <div style="display:flex;gap:6px;">
          <input class="bl-input inp-scene-idea" style="flex:1;" placeholder="输入场景，如：机械臂桌面抓取测试台" value="${(st.idea || "机械臂桌面抓取测试台").replace(/"/g, "&quot;")}" />
          <select class="bl-select sel-scene-cnt" style="width:74px;" title="拆解物体数量">
            <option value="2">2 个</option>
            <option value="3" selected>3 个</option>
            <option value="4">4 个</option>
            <option value="5">5 个</option>
          </select>
        </div>
        <div class="n-btn-row">
          <button class="bl-btn orange btn-decomp-ai">✨ AI 拆解场景</button>
          <button class="bl-btn btn-decomp-demo" title="零费用生成 3 个示例刚体清单，立即测试 DAG 动态并发">🎲 示例拆解 (0费用)</button>
        </div>
        <div class="scene-items-list"></div>
        <div class="fanout-panel">
          <div style="font-size:11.5px;font-weight:600;color:#a5c7ff;">动态并发展开 (Fan-Out → Barrier 汇聚)</div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <select class="bl-select sel-fo-img" title="并发各分支使用的生图引擎">
              <option value="demo_mock">生图: 示例图 (0费用)</option>
              <option value="cloud_api">生图: 云端 API (Qwen/豆包)</option>
              <option value="comfyui">生图: 本地 ComfyUI</option>
            </select>
            <select class="bl-select sel-fo-3d" title="并发各分支使用的 3D 引擎">
              <option value="demo_preset">3D: 凹面预设 (0费用)</option>
              <option value="tripo_v3">3D: Tripo v3 (计费)</option>
            </select>
          </div>
          <button class="bl-btn green full btn-run-fanout">🚀 动态并发展开 → 汇聚进 MuJoCo</button>
        </div>
      </div>

      <div class="n-badge-box note-box" style="display:${st.notes ? "block" : "none"};">${st.notes || ""}</div>
    `;

    const singleWrap = body.querySelector(".p-single-wrap");
    const sceneWrap = body.querySelector(".p-scene-wrap");
    const selPModel = body.querySelector(".sel-p-model");
    const inpIdea = body.querySelector(".inp-idea");

    const syncPromptModels = () => {
      const provId = state.secrets?.llm_provider || "dashscope_qwen";
      const preset = (state.env?.provider_presets?.llm || []).find((x) => x.id === provId);
      const curDefault = state.secrets?.llm_model || preset?.model || "deepseek-chat";
      const list = Array.from(new Set([
        ...(state.fetchedLlmModels || []),
        ...(preset?.models || []),
        curDefault,
      ].filter(Boolean)));
      const prevVal = spec.data.model || selPModel.value || curDefault;
      selPModel.innerHTML = list.map((m) => `<option value="${m}" ${m === prevVal ? "selected" : ""}>${m}</option>`).join("");
      if (!list.includes(prevVal) && list.length) selPModel.value = curDefault;
    };
    selPModel.addEventListener("change", () => {
      spec.data.model = selPModel.value;
      scheduleSaveGraph();
    });
    el._syncModels = syncPromptModels;
    syncPromptModels();
    const inpSceneIdea = body.querySelector(".inp-scene-idea");
    const txtPos = body.querySelector(".txt-pos");
    const inpNeg = body.querySelector(".inp-neg");
    const noteBox = body.querySelector(".note-box");
    const listEl = body.querySelector(".scene-items-list");

    let curMode = initMode;
    let sceneItems = Array.isArray(st.scene_items) ? st.scene_items : [];

    const renderSceneList = () => {
      if (!sceneItems.length) {
        listEl.innerHTML = `<div style="font-size:11.5px;color:#8c95a6;text-align:center;padding:12px 6px;">点击上方「AI 拆解」或「示例拆解 (0费用)」生成可并发的物体清单</div>`;
        return;
      }
      listEl.innerHTML = "";
      sceneItems.forEach((item, idx) => {
        const card = document.createElement("div");
        card.className = "scene-item-card";
        card.innerHTML = `
          <div class="scene-item-head">
            <label class="check-row" style="font-weight:600;">
              <input type="checkbox" class="si-chk" ${item.enabled !== false ? "checked" : ""} />
              <span>${item.name || item.id}</span>
            </label>
            <span class="scene-item-meta">${Number(item.suggested_height_m || 0.14).toFixed(2)}m · ${item.fixed ? "固定底座" : `${Number(item.suggested_mass_kg || 0.35).toFixed(2)}kg`}</span>
          </div>
          <textarea class="scene-item-prompt">${item.positive_prompt || ""}</textarea>
        `;
        card.querySelector(".si-chk").addEventListener("change", (e) => {
          sceneItems[idx].enabled = e.target.checked;
          persistPromptState();
        });
        card.querySelector(".scene-item-prompt").addEventListener("input", (e) => {
          sceneItems[idx].positive_prompt = e.target.value;
        });
        card.querySelector(".scene-item-prompt").addEventListener("blur", () => persistPromptState());
        listEl.appendChild(card);
      });
    };

    const persistPromptState = () => {
      const payload = {
        ...(state.nodesState[spec.id] || {}),
        kind: "prompt",
        mode: curMode,
        idea: curMode === "scene" ? inpSceneIdea.value : inpIdea.value,
        positive_prompt: txtPos.value,
        negative_prompt: inpNeg.value,
        multiview: body.querySelector(".chk-mv").checked,
        scene_items: sceneItems,
      };
      state.nodesState[spec.id] = payload;
      if (state.jobId) API.savePrompt(state.jobId, spec.id, payload).catch(() => {});
    };

    const pushDownstream = () => {
      state.nodesState[spec.id] = {
        ...(state.nodesState[spec.id] || {}),
        kind: "prompt",
        mode: curMode,
        idea: curMode === "scene" ? inpSceneIdea.value : inpIdea.value,
        positive_prompt: txtPos.value,
        negative_prompt: inpNeg.value,
        multiview: body.querySelector(".chk-mv").checked,
        scene_items: sceneItems,
      };
      for (const e of graph.getOutgoing(spec.id)) {
        graph.nodes.get(e.toNode)?.el._syncUpstreamPrompt?.();
      }
    };

    body.querySelectorAll(".p-mode-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        curMode = b.dataset.pm;
        spec.data.mode = curMode;
        body.querySelectorAll(".p-mode-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        singleWrap.style.display = curMode === "single" ? "flex" : "none";
        sceneWrap.style.display = curMode === "scene" ? "flex" : "none";
        if (curMode === "scene") renderSceneList();
        graph.redrawEdges();
        scheduleSaveGraph();
      });
    });

    txtPos.addEventListener("input", pushDownstream);
    inpNeg.addEventListener("input", pushDownstream);
    txtPos.addEventListener("blur", persistPromptState);

    body.querySelector(".btn-opt").addEventListener("click", async () => {
      const idea = inpIdea.value.trim();
      if (!idea) { appendLog({ level: "warn", message: "请先输入你想生成的物体描述。" }); return; }
      const btn = body.querySelector(".btn-opt");
      btn.disabled = true;
      btn.textContent = "⏳ AI 优化提示词中...";
      el.classList.add("running");
      try {
        const res = await API.optimizePrompt(state.jobId, spec.id, {
          idea,
          multiview: body.querySelector(".chk-mv").checked,
          transparent_bg: body.querySelector(".chk-alpha").checked,
          model: selPModel.value || null,
        });
        state.nodesState[spec.id] = res;
        txtPos.value = res.positive_prompt || "";
        inpNeg.value = res.negative_prompt || "";
        noteBox.style.display = "block";
        noteBox.className = "n-badge-box ok note-box";
        noteBox.textContent = `${res.notes || "优化完成"}（建议高度 ${res.suggested_height_m}m · ${res.latency_ms || 0}ms）`;
        el.querySelector(".node-status-dot").className = "node-status-dot done";
        pushDownstream();
      } catch (err) {
        noteBox.style.display = "block";
        noteBox.className = "n-badge-box err note-box";
        noteBox.textContent = err.message;
        if (err.message.includes("API Key")) openSecretsModal();
      } finally {
        btn.disabled = false;
        btn.textContent = "✨ AI 优化提示词 (Qwen / DS)";
        el.classList.remove("running");
      }
    });

    const runDecompose = async (demo) => {
      const idea = inpSceneIdea.value.trim() || "机械臂桌面抓取测试台";
      const cnt = parseInt(body.querySelector(".sel-scene-cnt").value, 10) || 3;
      const btn = body.querySelector(demo ? ".btn-decomp-demo" : ".btn-decomp-ai");
      const origTxt = btn.textContent;
      btn.disabled = true;
      btn.textContent = "⏳ 拆解中...";
      el.classList.add("running");
      try {
        const res = await API.decomposePrompt(state.jobId, spec.id, {
          scene_idea: idea,
          max_objects: cnt,
          demo,
          model: selPModel.value || null,
        });
        state.nodesState[spec.id] = res;
        sceneItems = res.scene_items || [];
        renderSceneList();
        noteBox.style.display = "block";
        noteBox.className = "n-badge-box ok note-box";
        noteBox.textContent = res.notes || res.scene_summary || `已拆解 ${sceneItems.length} 个物体`;
        el.querySelector(".node-status-dot").className = "node-status-dot done";
        graph.redrawEdges();
      } catch (err) {
        noteBox.style.display = "block";
        noteBox.className = "n-badge-box err note-box";
        noteBox.textContent = err.message;
        if (err.message.includes("API Key")) openSecretsModal();
      } finally {
        btn.disabled = false;
        btn.textContent = origTxt;
        el.classList.remove("running");
      }
    };
    body.querySelector(".btn-decomp-ai").addEventListener("click", () => runDecompose(false));
    body.querySelector(".btn-decomp-demo").addEventListener("click", () => runDecompose(true));

    body.querySelector(".btn-run-fanout").addEventListener("click", async () => {
      if (!state.jobId) return;
      if (!sceneItems.length) {
        await runDecompose(true);
      }
      const imgMode = body.querySelector(".sel-fo-img").value;
      const meshMode = body.querySelector(".sel-fo-3d").value;
      const enabledCnt = sceneItems.filter((x) => x.enabled !== false).length;
      if (!enabledCnt) { appendLog({ level: "warn", message: "请至少勾选 1 个要生成的物体。" }); return; }
      if (meshMode === "tripo_v3" && !confirm(`即将并行向 Tripo3D v3 提交 ${enabledCnt} 个计费任务（已命中缓存的物体会自动跳过）。确认继续？`)) {
        return;
      }

      const btn = body.querySelector(".btn-run-fanout");
      btn.disabled = true;
      btn.textContent = `⏳ 正在并发生成 ${enabledCnt} 个物体...`;
      try {
        const res = await API.runSceneFanout(state.jobId, {
          prompt_node_id: spec.id,
          items: sceneItems,
          image_mode: imgMode,
          mesh_mode: meshMode,
          barrier_policy: $("#dag-barrier-policy")?.value || "skip_failed",
          force_rerun: $("#dag-force-rerun")?.checked || false,
        });
        noteBox.style.display = "block";
        noteBox.className = "n-badge-box ok note-box";
        noteBox.textContent = `✅ 并发展开完成：成功 ${res.succeeded} 个，缓存跳过 ${res.cached_branches} 个，耗时 ${(res.total_ms / 1000).toFixed(1)}s`;
      } catch (err) {
        noteBox.style.display = "block";
        noteBox.className = "n-badge-box err note-box";
        noteBox.textContent = err.message;
      } finally {
        btn.disabled = false;
        btn.textContent = "🚀 动态并发展开 → 汇聚进 MuJoCo";
      }
    });

    renderSceneList();
    el._refresh = (nst) => {
      if (!nst) return;
      if (Array.isArray(nst.scene_items)) {
        sceneItems = nst.scene_items;
        renderSceneList();
      }
      if (nst.positive_prompt || (nst.scene_items && nst.scene_items.length)) {
        el.querySelector(".node-status-dot").className = "node-status-dot done";
      }
    };
    return el;
  }

  // ===== 02 · MULTI-SOURCE IMAGE NODE (CLOUD QWEN/SEEDREAM/GEMINI + T2I & I2I + BANANA + HISTORY) =====
  if (spec.type === "image_gen") {
    const mode = spec.data.mode || "cloud_api";
    const initTask = spec.data.task || "t2i";
    const el = makeNodeShell(
      spec,
      spec.data.title || "02 · 文生图 & 图生图",
      [
        { port: "prompt", dtype: "prompt", label: "Prompt" },
        { port: "ref_image", dtype: "image", label: "Ref Image (图生图)" },
      ],
      { port: "image", dtype: "image", label: "Image" }
    );
    const body = el.querySelector(".node-body");
    const i2iPresets = state.env?.i2i_presets || [];
    const i2iOpts = [`<option value="">自定义编辑指令</option>`]
      .concat(i2iPresets.map((p) => `<option value="${p.id}">${p.label}</option>`))
      .join("");

    body.innerHTML = `
      <div class="n-row">
        <span class="n-label">生图后端</span>
        <select class="bl-select sel-mode">
          <option value="cloud_api" ${mode === "cloud_api" || mode === "dashscope_qwen" ? "selected" : ""}>云端 API (当前设置: 百炼 Qwen / 豆包)</option>
          <option value="banana_manual" ${mode === "banana_manual" ? "selected" : ""}>Banana 3 手动 (复制 + Ctrl+V)</option>
          <option value="demo_mock" ${mode === "demo_mock" ? "selected" : ""}>示例预览图 (0费用测并发)</option>
          <option value="comfyui" ${mode === "comfyui" ? "selected" : ""}>本地 ComfyUI API (:8188)</option>
          <option value="local_diffusers" ${mode === "local_diffusers" ? "selected" : ""}>本地 Diffusers 子进程 (8GB安全)</option>
        </select>
      </div>

      <div class="segmented img-task-seg" style="width:100%;display:${mode === "banana_manual" ? "none" : "inline-flex"};">
        <button class="seg-btn ${initTask === "t2i" ? "active" : ""}" data-tk="t2i" style="flex:1;">文生图 (T2I)</button>
        <button class="seg-btn ${initTask === "i2i" ? "active" : ""}" data-tk="i2i" style="flex:1;">图生图 / 重绘 (I2I)</button>
      </div>

      <!-- Main Output Image Preview -->
      <div class="node-img-box" title="点击上传本地图片，或选中此节点后按 Ctrl+V 直接粘贴">
        <img class="img-prev" style="display:none;" alt="Preview" />
        <div class="node-img-placeholder"><b>Ctrl+V</b> 粘贴图片 · 点击上传<br/>或点击下方按钮调用云端 API 生成</div>
        <input type="file" class="img-file" accept="image/*" hidden />
      </div>

      <!-- Candidate History Strip -->
      <div class="hist-strip" style="display:none;"></div>

      <!-- I2I Reference Image Panel -->
      <div class="i2i-panel" style="display:none;flex-direction:column;gap:6px;">
        <div class="ref-img-strip">
          <img class="ref-thumb" alt="Ref" style="display:none;" />
          <div style="flex:1;min-width:0;">
            <div class="ref-status" style="font-size:11.5px;color:#cfd6e3;font-weight:600;">参考底图（图生图输入）</div>
            <div style="font-size:10.5px;color:#8e97a8;">可上传底图，或直接将上游图片连入 Ref Image 口</div>
          </div>
          <div style="display:flex;flex-direction:column;gap:4px;">
            <button class="bl-btn xs btn-up-ref">传底图</button>
            <button class="bl-btn xs btn-clr-ref" style="display:none;">清空</button>
          </div>
          <input type="file" class="ref-file" accept="image/*" hidden />
        </div>
        <div class="n-row">
          <span class="n-label">重绘预设</span>
          <select class="bl-select sel-i2i-preset">${i2iOpts}</select>
        </div>
        <div class="n-row">
          <span class="n-label">重绘幅度</span>
          <div class="sc-strength"></div>
        </div>
      </div>

      <!-- Banana Manual Controls -->
      <div class="mode-banana">
        <div class="n-badge-box upstream-p" style="max-height:58px;overflow-y:auto;">(连入 01 Prompt 节点后自动显示)</div>
        <div class="n-btn-row" style="margin-top:6px;">
          <button class="bl-btn orange xs btn-copy-up">复制上游 Prompt</button>
          <button class="bl-btn xs btn-up-img">本地选图</button>
        </div>
      </div>

      <!-- Cloud / Local Generation Controls -->
      <div class="mode-gen" style="display:none;flex-direction:column;gap:6px;">
        <div class="n-badge-box upstream-p-gen" style="max-height:50px;overflow-y:auto;font-size:11px;">(将自动读取上游 01 Prompt)</div>
        <div class="local-extra" style="display:none;grid-template-columns:1fr 78px 82px;gap:5px;">
          <input class="bl-input inp-model" placeholder="模型覆盖 (可留空)" value="${spec.data.model || ""}" />
          <input class="bl-input inp-steps" type="number" value="${spec.data.steps || 8}" title="Steps" placeholder="步数" />
          <input class="bl-input inp-size" type="number" value="${spec.data.size || 1024}" step="128" title="Resolution" placeholder="尺寸" />
        </div>
        <button class="bl-btn green full btn-gen-img">✨ 立即生成图片</button>
      </div>

      <label class="check-row"><input type="checkbox" class="chk-crop" checked /> 自动去白边居中补方（大幅提升 Tripo 3D 质量）</label>
    `;

    const selMode = body.querySelector(".sel-mode");
    const taskSeg = body.querySelector(".img-task-seg");
    const boxBanana = body.querySelector(".mode-banana");
    const boxGen = body.querySelector(".mode-gen");
    const localExtra = body.querySelector(".local-extra");
    const i2iPanel = body.querySelector(".i2i-panel");
    const upPromptBox = body.querySelector(".upstream-p");
    const upPromptGen = body.querySelector(".upstream-p-gen");
    const fileInp = body.querySelector(".img-file");
    const refInp = body.querySelector(".ref-file");
    const chkCrop = body.querySelector(".chk-crop");
    const histStrip = body.querySelector(".hist-strip");
    const btnGen = body.querySelector(".btn-gen-img");

    let curTask = initTask;
    const scStrength = createScrubber(body.querySelector(".sc-strength"), {
      min: 0.15, max: 0.95, step: 0.05, value: spec.data.strength ?? 0.58, unit: "denoise", decimals: 2,
      onChange: (v) => { spec.data.strength = v; },
    });

    body.querySelector(".sel-i2i-preset").addEventListener("change", (e) => {
      const found = i2iPresets.find((p) => p.id === e.target.value);
      if (found) scStrength.setValue(found.strength);
    });

    const getUpstreamPrompt = () => {
      const inc = graph.getIncoming(spec.id, "prompt");
      if (!inc.length) return { pos: "", neg: "" };
      const pst = state.nodesState[inc[0].fromNode] || {};
      return { pos: pst.positive_prompt || pst.idea || "", neg: pst.negative_prompt || "" };
    };

    const syncModeUi = () => {
      const m = selMode.value;
      spec.data.mode = m;
      const isManual = m === "banana_manual";
      const isLocal = m === "comfyui" || m === "local_diffusers";
      taskSeg.style.display = isManual || m === "demo_mock" ? "none" : "inline-flex";
      boxBanana.style.display = isManual ? "block" : "none";
      boxGen.style.display = isManual ? "none" : "flex";
      localExtra.style.display = isLocal ? "grid" : "none";
      i2iPanel.style.display = !isManual && m !== "demo_mock" && curTask === "i2i" ? "flex" : "none";
      if (m === "cloud_api") {
        const prov = state.secrets?.img_provider || "dashscope_qwen";
        const pname = prov === "dashscope_qwen" ? "百炼 Qwen" : prov === "volcengine_seedream" ? "火山豆包" : prov === "gemini_banana" ? "Gemini" : "云端 API";
        btnGen.textContent = curTask === "i2i" ? `✨ ${pname} 图生图重绘` : `✨ ${pname} 文生图`;
      } else if (m === "demo_mock") {
        btnGen.textContent = "🎲 生成示例预览图 (0费用)";
      } else {
        btnGen.textContent = curTask === "i2i" ? "▶ 本地 I2I 重绘 (完后释放显存)" : "▶ 本地生图 (完后释放显存)";
      }
      graph.redrawEdges();
    };

    selMode.addEventListener("change", () => { syncModeUi(); scheduleSaveGraph(); });
    body.querySelectorAll(".img-task-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        curTask = b.dataset.tk;
        spec.data.task = curTask;
        body.querySelectorAll(".img-task-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        syncModeUi();
        scheduleSaveGraph();
      });
    });
    syncModeUi();

    el._syncUpstreamPrompt = () => {
      const { pos } = getUpstreamPrompt();
      const txt = pos || "(未连入 01 Prompt 节点，或提示词为空)";
      upPromptBox.textContent = txt;
      upPromptGen.textContent = txt;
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

    body.querySelector(".btn-up-ref").addEventListener("click", () => refInp.click());
    refInp.addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f || !state.jobId) return;
      try {
        const res = await API.uploadRefImage(state.jobId, spec.id, f);
        state.nodesState[spec.id] = res;
        el._refresh(res);
      } catch (err) {
        appendLog({ level: "error", message: err.message });
      }
      e.target.value = "";
    });
    body.querySelector(".btn-clr-ref").addEventListener("click", async () => {
      if (!state.jobId) return;
      const res = await API.clearRefImage(state.jobId, spec.id);
      state.nodesState[spec.id] = res;
      el._refresh(res);
    });

    body.querySelector(".btn-copy-up").addEventListener("click", async () => {
      const { pos } = getUpstreamPrompt();
      if (!pos) { appendLog({ level: "warn", message: "上游没有提示词，请先在 01 节点优化或填写。" }); return; }
      await navigator.clipboard.writeText(pos);
      appendLog({ level: "ok", message: `[${spec.id}] 已复制 Prompt！去 Banana 3 出图后回来按 Ctrl+V 粘贴即可。` });
    });

    btnGen.addEventListener("click", async () => {
      const { pos, neg } = getUpstreamPrompt();
      const m = selMode.value;
      if (!pos && m !== "demo_mock") {
        appendLog({ level: "warn", message: "请先连入 01 Prompt 节点并生成提示词。" });
        return;
      }
      const refInc = graph.getIncoming(spec.id, "ref_image");
      const origTxt = btnGen.textContent;
      btnGen.disabled = true;
      btnGen.textContent = "⏳ 正在生成图片...";
      el.classList.add("running");
      try {
        const res = await API.generateImage(state.jobId, spec.id, {
          mode: m,
          prompt: pos || "ceramic mug",
          negative_prompt: neg,
          model: body.querySelector(".inp-model").value.trim() || null,
          steps: parseInt(body.querySelector(".inp-steps").value, 10) || 8,
          size: parseInt(body.querySelector(".inp-size").value, 10) || 1024,
          auto_crop: chkCrop.checked,
          use_i2i: curTask === "i2i" && m !== "demo_mock",
          source_ref_node_id: refInc.length ? refInc[0].fromNode : null,
          strength: scStrength.value,
          i2i_preset: body.querySelector(".sel-i2i-preset").value,
        });
        state.nodesState[spec.id] = res;
        el._refresh(res);
      } catch (err) {
        appendLog({ level: "error", message: err.message });
        if (err.message.includes("API Key")) openSecretsModal();
      } finally {
        btnGen.disabled = false;
        btnGen.textContent = origTxt;
        el.classList.remove("running");
      }
    });

    el._refresh = (nst) => {
      el._syncUpstreamPrompt();
      syncModeUi();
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

      // Reference image preview
      const refThumb = body.querySelector(".ref-thumb");
      const btnClrRef = body.querySelector(".btn-clr-ref");
      const refStatus = body.querySelector(".ref-status");
      if (nst?.ref_image_url) {
        refThumb.src = `${nst.ref_image_url}?t=${Date.now()}`;
        refThumb.style.display = "block";
        btnClrRef.style.display = "inline-flex";
        refStatus.textContent = `已加载底图: ${nst.ref_image_file || "ref.png"}`;
      } else {
        refThumb.style.display = "none";
        btnClrRef.style.display = "none";
        refStatus.textContent = "参考底图（图生图输入）";
      }

      // Candidate history gallery
      const hist = nst?.history || [];
      if (hist.length > 1) {
        histStrip.style.display = "flex";
        histStrip.innerHTML = "";
        hist.forEach((h) => {
          const im = document.createElement("img");
          im.className = `hist-thumb ${h.file === nst.image_file ? "active" : ""}`;
          im.src = `${h.url}?t=${h.ts || 1}`;
          im.title = `切换到 ${h.file} (${h.source || ""})`;
          im.addEventListener("click", async () => {
            try {
              const updated = await API.selectImageHistory(state.jobId, spec.id, h.file);
              state.nodesState[spec.id] = updated;
              el._refresh(updated);
            } catch (e) {
              appendLog({ level: "error", message: e.message });
            }
          });
          histStrip.appendChild(im);
        });
      } else {
        histStrip.style.display = "none";
      }
    };
    return el;
  }

  // ===== 03 · TRIPO 3D (REAL v3 API + H/P SERIES + RESUME / LOCAL UPLOAD / DEMO) =====
  if (spec.type === "tripo_mesh") {
    const mode = spec.data.mode || "demo_preset";
    const preset = spec.data.preset || "ceramic_mug";
    const tripoModel = spec.data.model_version || "v3.1-20260211";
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
        <span class="n-label">生成模式</span>
        <select class="bl-select sel-tmode">
          <option value="tripo_v3" ${mode === "tripo_v3" ? "selected" : ""}>Tripo v3 真 API (按量计费)</option>
          <option value="demo_preset" ${mode === "demo_preset" ? "selected" : ""}>示例凹面模型 (0 费用)</option>
        </select>
      </div>
      <div class="t-demo-row n-row">
        <span class="n-label">内置示例</span>
        <select class="bl-select sel-preset">${presetOpts}</select>
      </div>
      <div class="t-api-opts" style="display:none;flex-direction:column;gap:6px;">
        <div class="n-row">
          <span class="n-label">模型系列</span>
          <select class="bl-select sel-tmodel">
            <option value="v3.1-20260211" ${tripoModel === "v3.1-20260211" ? "selected" : ""}>H3.1 Standard (均衡推荐)</option>
            <option value="v3.5-20261108" ${tripoModel === "v3.5-20261108" ? "selected" : ""}>H3.5 High-Detail (高细节)</option>
            <option value="P2-20260801" ${tripoModel === "P2-20260801" ? "selected" : ""}>P2 Clean Low-Poly (仿真低模)</option>
          </select>
        </div>
        <div style="display:flex;gap:12px;">
          <label class="check-row"><input type="checkbox" class="chk-pbr" checked /> HD PBR 贴图</label>
          <label class="check-row"><input type="checkbox" class="chk-quad" ${spec.data.quad ? "checked" : ""} /> Quad 四边面</label>
        </div>
      </div>
      <button class="bl-btn orange full btn-run-tripo">▶ 生成 3D 并自动更新下游</button>
      <button class="bl-btn primary full btn-resume-tripo" style="display:${st.pending_task_id ? "inline-flex" : "none"};">↻ 断点续拉未完成任务</button>
      <div class="prog-track"><div class="prog-bar"></div></div>
      <label class="bl-btn full" style="cursor:pointer;">
        上传本地 .glb / .obj / .stl
        <input type="file" class="mesh-file" accept=".glb,.gltf,.obj,.stl" hidden />
      </label>
      <div class="n-badge-box mesh-info">未生成网格</div>
    `;

    const selMode = body.querySelector(".sel-tmode");
    const selPreset = body.querySelector(".sel-preset");
    const selTModel = body.querySelector(".sel-tmodel");
    const demoRow = body.querySelector(".t-demo-row");
    const apiOpts = body.querySelector(".t-api-opts");
    const btnResume = body.querySelector(".btn-resume-tripo");
    const progTrack = body.querySelector(".prog-track");
    const progBar = body.querySelector(".prog-bar");

    const syncTMode = () => {
      const m = selMode.value;
      spec.data.mode = m;
      demoRow.style.display = m === "demo_preset" ? "grid" : "none";
      apiOpts.style.display = m === "tripo_v3" ? "flex" : "none";
      body.querySelector(".btn-run-tripo").textContent =
        m === "tripo_v3" ? "▶ 提交 Tripo v3 API (计费)" : "▶ 生成示例 GLB 并刷新下游";
    };
    selMode.addEventListener("change", () => { syncTMode(); scheduleSaveGraph(); });
    selPreset.addEventListener("change", () => { spec.data.preset = selPreset.value; scheduleSaveGraph(); });
    selTModel.addEventListener("change", () => { spec.data.model_version = selTModel.value; scheduleSaveGraph(); });
    body.querySelector(".chk-quad").addEventListener("change", (e) => { spec.data.quad = e.target.checked; scheduleSaveGraph(); });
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
        if (!confirm("确认提交图片到 Tripo3D v3 官方 API？这将消耗你的 Tripo 积分。")) return;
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
          model_version: selTModel.value,
          pbr: body.querySelector(".chk-pbr").checked,
          quad: body.querySelector(".chk-quad").checked,
        });
        state.nodesState[spec.id] = res;
        el._refresh(res);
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

    btnResume.addEventListener("click", async () => {
      if (!state.jobId) return;
      btnResume.disabled = true;
      el.classList.add("running");
      try {
        const res = await API.resumeTripo(state.jobId, spec.id);
        state.nodesState[spec.id] = res;
        el._refresh(res);
        await cascadeFromNode(spec.id);
      } catch (err) {
        body.querySelector(".mesh-info").className = "n-badge-box err mesh-info";
        body.querySelector(".mesh-info").textContent = err.message;
      } finally {
        btnResume.disabled = false;
        el.classList.remove("running");
        setTimeout(() => progTrack.classList.remove("visible"), 1200);
      }
    });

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
      btnResume.style.display = nst?.pending_task_id ? "inline-flex" : "none";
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

  const minWidths = { prompt_opt: 326, image_gen: 332, tripo_mesh: 296, blender_process: 356, mujoco_sim: 382, dual_export: 300 };
  const gSpec = snapshot.graph || defaultGraphSpec();
  graph.clear();
  for (const n of gSpec.nodes || []) {
    if (minWidths[n.type] && (!n.width || n.width < minWidths[n.type])) {
      n.width = minWidths[n.type];
    }
    addNodeToGraph(n);
  }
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

// ---------- API Keys Modal (Presets + DashScope Reuse + 1-Click Connectivity Test) ----------
function updateKeyPills(sec) {
  state.secrets = sec;
  const pLlm = $("#pill-llm");
  const llmProv = sec.llm_provider === "dashscope_qwen" ? "Qwen" : sec.llm_provider === "deepseek" ? "DS" : "LLM";
  pLlm.textContent = sec.llm_api_key_set ? `${llmProv} ✓` : `${llmProv} 未配`;
  pLlm.className = `env-pill clickable ${sec.llm_api_key_set ? "ok" : "warn"}`;

  const pImg = $("#pill-img");
  const imgProv = sec.img_provider === "dashscope_qwen" ? "Qwen图" : sec.img_provider === "volcengine_seedream" ? "豆包图" : sec.img_provider === "gemini_banana" ? "Banana" : "生图";
  pImg.textContent = sec.img_effective_key_set ? `${imgProv} ✓` : `${imgProv} 未配`;
  pImg.className = `env-pill clickable ${sec.img_effective_key_set ? "ok" : "warn"}`;

  const pTr = $("#pill-tripo");
  pTr.textContent = sec.tripo_api_key_set ? "Tripo ✓" : "Tripo 未配";
  pTr.className = `env-pill clickable ${sec.tripo_api_key_set ? "ok" : "warn"}`;
}

function populateProviderSelects() {
  const presets = state.env?.provider_presets || { llm: [], image: [] };
  const llmSel = $("#sec-llm-provider");
  const imgSel = $("#sec-img-provider");
  if (!llmSel.options.length && presets.llm?.length) {
    llmSel.innerHTML = presets.llm.map((p) => `<option value="${p.id}">${p.label}</option>`).join("");
  }
  if (!imgSel.options.length && presets.image?.length) {
    imgSel.innerHTML = presets.image.map((p) => `<option value="${p.id}">${p.label}</option>`).join("");
  }
}

function populateModelSelect(selEl, models, currentVal, customInputEl = null) {
  const uniq = Array.from(new Set([...(models || []), currentVal].filter(Boolean)));
  selEl.innerHTML = uniq.map((m) => `<option value="${m}">${m}</option>`).join("")
    + (customInputEl ? `<option value="__custom__">自定义模型 ID…</option>` : "");
  if (currentVal && uniq.includes(currentVal)) {
    selEl.value = currentVal;
    if (customInputEl) {
      customInputEl.value = currentVal;
      customInputEl.style.display = "none";
    }
  } else if (uniq.length) {
    selEl.value = uniq[0];
    if (customInputEl) {
      customInputEl.value = uniq[0];
      customInputEl.style.display = "none";
    }
  }
}

function getModalLlmModel() {
  const sel = $("#sec-llm-model-sel");
  return sel.value === "__custom__" ? $("#sec-llm-model").value.trim() : sel.value;
}

function collectModalFormValues() {
  return {
    llm_provider: $("#sec-llm-provider").value,
    llm_api_key: $("#sec-llm-key").value,
    llm_base_url: $("#sec-llm-url").value,
    llm_model: getModalLlmModel(),
    img_provider: $("#sec-img-provider").value,
    img_api_key: $("#sec-img-key").value,
    img_reuse_llm_key: $("#sec-img-reuse").checked,
    img_base_url: $("#sec-img-url").value,
    img_model: $("#sec-img-model-sel").value || $("#sec-img-model").value,
    img_i2i_model: $("#sec-img-i2i-sel").value || $("#sec-img-i2i-model").value,
    tripo_api_key: $("#sec-tripo-key").value,
    tripo_base_url: $("#sec-tripo-url").value,
    tripo_model: $("#sec-tripo-model").value,
    local_diffusers_model: $("#sec-diffusers").value,
    local_comfy_url: $("#sec-comfy-url").value,
    local_comfy_ckpt: $("#sec-comfy-ckpt").value,
  };
}

function syncImageReuseRow() {
  const isDash = $("#sec-img-provider").value === "dashscope_qwen";
  $("#wrap-reuse-llm").style.display = isDash ? "flex" : "none";
}

function syncLlmModelsDropdown(providerId, selectedModel, extraModels = []) {
  const p = (state.env?.provider_presets?.llm || []).find((x) => x.id === providerId);
  const models = [...(extraModels || []), ...(p?.models || [])];
  populateModelSelect($("#sec-llm-model-sel"), models, selectedModel || p?.model || "deepseek-chat", $("#sec-llm-model"));
}

function syncImgModelsDropdown(providerId, t2iModel, i2iModel) {
  const p = (state.env?.provider_presets?.image || []).find((x) => x.id === providerId);
  populateModelSelect($("#sec-img-model-sel"), p?.models || [p?.model], t2iModel || p?.model);
  populateModelSelect($("#sec-img-i2i-sel"), p?.i2i_models || p?.models || [p?.i2i_model], i2iModel || p?.i2i_model || p?.model);
}

async function openSecretsModal() {
  renderer.setSuspended(true);
  populateProviderSelects();
  const sec = await API.getSecrets();
  const llmProv = sec.llm_provider || "dashscope_qwen";
  $("#sec-llm-provider").value = llmProv;
  $("#sec-llm-key").value = sec.llm_api_key || "";
  $("#sec-llm-url").value = sec.llm_base_url || "";
  syncLlmModelsDropdown(llmProv, sec.llm_model, state.fetchedLlmModels);
  $("#st-llm").textContent = sec.llm_api_key_set ? "已配置 ✓" : "未配置";
  $("#st-llm").className = `env-pill ${sec.llm_api_key_set ? "ok" : "warn"}`;

  const imgProv = sec.img_provider || "dashscope_qwen";
  $("#sec-img-provider").value = imgProv;
  $("#sec-img-key").value = sec.img_api_key || "";
  $("#sec-img-reuse").checked = sec.img_reuse_llm_key !== false;
  $("#sec-img-url").value = sec.img_base_url || "";
  syncImgModelsDropdown(imgProv, sec.img_model, sec.img_i2i_model);
  $("#st-img").textContent = sec.img_reusing_llm_key ? "复用百炼 Key ✓" : sec.img_effective_key_set ? "已配置 ✓" : "未配置";
  $("#st-img").className = `env-pill ${sec.img_effective_key_set ? "ok" : "warn"}`;
  syncImageReuseRow();

  $("#sec-tripo-key").value = sec.tripo_api_key || "";
  $("#sec-tripo-url").value = sec.tripo_base_url || "";
  $("#sec-tripo-model").value = sec.tripo_model || "";
  $("#st-tripo").textContent = sec.tripo_api_key_set ? "已配置 ✓" : "未配置";
  $("#st-tripo").className = `env-pill ${sec.tripo_api_key_set ? "ok" : "warn"}`;

  $("#sec-diffusers").value = sec.local_diffusers_model || "";
  $("#sec-comfy-url").value = sec.local_comfy_url || "";
  $("#sec-comfy-ckpt").value = sec.local_comfy_ckpt || "";

  ["llm", "img", "tripo"].forEach((k) => {
    const el = $(`#test-res-${k}`);
    el.className = "test-res-line";
    el.textContent = "";
  });
  $("#modal-backdrop").classList.add("visible");
}

function closeSecretsModal() {
  $("#modal-backdrop").classList.remove("visible");
  renderer.setSuspended(false);
}

$("#sec-llm-provider").addEventListener("change", (e) => {
  const p = (state.env?.provider_presets?.llm || []).find((x) => x.id === e.target.value);
  if (p) {
    $("#sec-llm-url").value = p.base_url;
    $("#sec-llm-key").placeholder = p.key_placeholder || "sk-...";
    state.fetchedLlmModels = [];
    syncLlmModelsDropdown(p.id, p.model, []);
  }
});

$("#sec-llm-model-sel").addEventListener("change", (e) => {
  const custom = e.target.value === "__custom__";
  $("#sec-llm-model").style.display = custom ? "block" : "none";
  if (custom) $("#sec-llm-model").focus();
});

$("#btn-fetch-llm-models").addEventListener("click", async () => {
  const btn = $("#btn-fetch-llm-models");
  const resEl = $("#test-res-llm");
  btn.disabled = true;
  btn.textContent = "⏳ 拉取中...";
  try {
    const r = await API.fetchLlmModels(collectModalFormValues());
    resEl.className = `test-res-line ${r.ok ? "ok" : "err"}`;
    resEl.textContent = `${r.ok ? "✅" : "❌"} ${r.message}`;
    if (r.ok && r.models?.length) {
      state.fetchedLlmModels = r.models;
      syncLlmModelsDropdown($("#sec-llm-provider").value, getModalLlmModel(), r.models);
      for (const n of graph.nodes.values()) n.el._syncModels?.();
    }
  } catch (err) {
    resEl.className = "test-res-line err";
    resEl.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "🔄 拉取模型";
  }
});

$("#sec-img-provider").addEventListener("change", (e) => {
  const p = (state.env?.provider_presets?.image || []).find((x) => x.id === e.target.value);
  if (p) {
    $("#sec-img-url").value = p.base_url;
    $("#sec-img-key").placeholder = p.key_placeholder || "sk-...";
    syncImgModelsDropdown(p.id, p.model, p.i2i_model || p.model);
  }
  syncImageReuseRow();
});

$$(".btn-eye").forEach((btn) => {
  btn.addEventListener("click", () => {
    const inp = $(`#${btn.dataset.target}`);
    if (!inp) return;
    inp.type = inp.type === "password" ? "text" : "password";
  });
});

async function runModalTest(service, btnId, resId) {
  const btn = $(btnId);
  const resEl = $(resId);
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = "⏳ 测试中...";
  resEl.className = "test-res-line";
  try {
    const r = await API.testSecrets(service, collectModalFormValues());
    resEl.className = `test-res-line ${r.ok ? "ok" : "err"}`;
    resEl.textContent = `${r.ok ? "✅" : "❌"} ${r.message}`;
  } catch (err) {
    resEl.className = "test-res-line err";
    resEl.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

$("#btn-test-llm").addEventListener("click", () => runModalTest("llm", "#btn-test-llm", "#test-res-llm"));
$("#btn-test-img").addEventListener("click", () => runModalTest("image", "#btn-test-img", "#test-res-img"));
$("#btn-test-tripo").addEventListener("click", () => runModalTest("tripo", "#btn-test-tripo", "#test-res-tripo"));

$("#pill-llm").addEventListener("click", openSecretsModal);
$("#pill-img").addEventListener("click", openSecretsModal);
$("#pill-tripo").addEventListener("click", openSecretsModal);

$("#btn-api-keys").addEventListener("click", openSecretsModal);
$("#btn-close-modal").addEventListener("click", closeSecretsModal);
$("#btn-cancel-modal").addEventListener("click", closeSecretsModal);
$("#btn-save-modal").addEventListener("click", async () => {
  const vals = collectModalFormValues();
  // Quick client-side guard against accidentally pasting a URL into an API Key box
  for (const [k, label] of [["llm_api_key", "LLM API Key"], ["img_api_key", "生图 API Key"], ["tripo_api_key", "Tripo API Key"]]) {
    const v = String(vals[k] || "").trim();
    if (v && !v.startsWith("***") && (v.startsWith("http://") || v.startsWith("https://") || v.includes("/"))) {
      appendLog({ level: "error", message: `${label} 中似乎粘贴了网址（${v.slice(0, 30)}），请清空并重新粘贴真实密钥！` });
      alert(`${label} 中似乎粘贴了网址而不是密钥，请重新粘贴正确的 API Key！`);
      return;
    }
  }
  const saved = await API.saveSecrets(vals);
  updateKeyPills(saved);
  for (const n of graph.nodes.values()) {
    if (n.type === "image_gen") n.el._refresh?.(state.nodesState[n.id]);
    if (n.type === "prompt_opt") n.el._syncModels?.();
  }
  closeSecretsModal();
});

// ---------- Topbar DAG Run & Resource Pool Telemetry ----------
const dagPop = $("#dag-popover");
$("#btn-dag-opts").addEventListener("click", (e) => {
  e.stopPropagation();
  const r = $("#btn-run-dag").getBoundingClientRect();
  dagPop.style.left = `${Math.max(12, r.left)}px`;
  dagPop.style.top = `${r.bottom + 6}px`;
  dagPop.classList.toggle("visible");
});
window.addEventListener("pointerdown", (e) => {
  if (!e.target.closest("#dag-popover") && !e.target.closest("#btn-dag-opts")) {
    dagPop.classList.remove("visible");
  }
});

function setDagRunBtnState(running) {
  state.dagRunning = running;
  const btn = $("#btn-run-dag");
  if (running) {
    btn.className = "bl-btn danger";
    btn.textContent = "■ 取消 DAG";
  } else {
    btn.className = "bl-btn green";
    btn.textContent = "▶ 运行 DAG";
  }
}

function updatePoolHud(pools) {
  if (!pools) return;
  for (const k of ["api", "cpu", "gpu"]) {
    const p = pools[k];
    const chip = $(`#pool-${k}`);
    if (!p || !chip) continue;
    const q = p.queued ? ` (+${p.queued})` : "";
    chip.textContent = `${k.toUpperCase()} ${p.active}/${p.limit}${q}`;
    chip.classList.toggle("busy", p.active > 0 || p.queued > 0);
  }
}

async function triggerRunDag() {
  if (!state.jobId) return;
  if (state.dagRunning) {
    await API.cancelDag(state.jobId);
    return;
  }
  dagPop.classList.remove("visible");
  setDagRunBtnState(true);
  for (const n of graph.nodes.values()) n.el._setDagStatus?.(null);
  try {
    const serialized = graph.serialize();
    await API.runDag(state.jobId, {
      graph: serialized,
      force_rerun: $("#dag-force-rerun").checked,
      allow_paid_tripo: $("#dag-allow-tripo").checked,
      barrier_policy: $("#dag-barrier-policy").value,
    });
  } catch (err) {
    appendLog({ level: "error", message: `DAG 运行失败: ${err.message}` });
  } finally {
    setDagRunBtnState(false);
  }
}

$("#btn-run-dag").addEventListener("click", triggerRunDag);
$("#btn-dag-go").addEventListener("click", triggerRunDag);
$("#btn-dag-validate").addEventListener("click", async () => {
  if (!state.jobId) return;
  try {
    const res = await API.validateDag(state.jobId, graph.serialize());
    const waveTxt = res.levels.map((lv, i) => `Wave ${i + 1}: [${lv.join(", ")}]`).join(" → ");
    appendLog({ level: "ok", message: `[DAG 校验通过] 无环 · 共 ${res.total_nodes} 节点 · ${waveTxt}` });
  } catch (err) {
    appendLog({ level: "error", message: `[DAG 环检测拦截] ${err.message}` });
  }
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
    const widths = { prompt_opt: 326, image_gen: 332, tripo_mesh: 296, blender_process: 356, mujoco_sim: 382, dual_export: 300 };
    addNodeToGraph({
      id, type,
      x: Math.round(state.ctxPos.x), y: Math.round(state.ctxPos.y),
      width: widths[type] || 310,
      data: type === "mujoco_sim" ? { engine: "win", nworld: 1, autostart: false, objProps: {} } : type === "image_gen" ? { mode: "cloud_api" } : {},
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
      if (ev.state?.kind === "blender" && ev.state.preview_glb_url) {
        await renderer.loadBlenderNodeAsset(ev.node_id, ev.state);
      }
      graph.nodes.get(ev.node_id)?.el._refresh?.(ev.state);
      if (ev.state?.kind === "mujoco") {
        const mjNode = graph.nodes.get(ev.node_id);
        if (mjNode) {
          mjNode.el._onInputsChanged?.(false);
          if (state.simStreams.has(ev.node_id)) {
            const cur = state.simStreams.get(ev.node_id);
            startNodeSim(ev.node_id, cur.engine, cur.nworld, cur.onUpdate);
          }
        }
      }
    } else if (ev.type === "dag_pool_stats" && ev.job_id === state.jobId) {
      updatePoolHud(ev.pools);
    } else if (ev.type === "dag_node_status" && ev.job_id === state.jobId) {
      graph.nodes.get(ev.node_id)?.el._setDagStatus?.(ev.status, ev.pool, ev.elapsed_ms, ev.detail);
      graph.setNodeFlowActive(ev.node_id, ev.status === "running");
    } else if (ev.type === "graph_reloaded" && ev.job_id === state.jobId) {
      const snap = await API.getJob(state.jobId);
      await loadProjectSnapshot(snap);
      requestAnimationFrame(() => graph.fitView(36));
    } else if (ev.type === "dag_started" && ev.job_id === state.jobId) {
      setDagRunBtnState(true);
    } else if (ev.type === "dag_finished" && ev.job_id === state.jobId) {
      setDagRunBtnState(false);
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
    appendLog({ level: "ok", message: "v3 DAG 仿真工作台就绪！点击「⚙ API 配置」一键接入百炼 Qwen / DeepSeek / Tripo，或在 01 节点测试「场景拆解 + 动态并发」。" });
  } catch (err) {
    appendLog({ level: "error", message: `Boot error: ${err.message}` });
  }
}

boot();
