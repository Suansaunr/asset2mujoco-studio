export async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: options.body instanceof FormData ? undefined : { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (data.detail) msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

const enc = encodeURIComponent;

export const API = {
  getEnv: () => apiJson("/api/env"),
  getSecrets: () => apiJson("/api/secrets"),
  saveSecrets: (payload) => apiJson("/api/secrets", { method: "POST", body: JSON.stringify(payload) }),
  testSecrets: (service, overrides = null) =>
    apiJson("/api/secrets/test", { method: "POST", body: JSON.stringify({ service, overrides }) }),
  fetchLlmModels: (overrides = null) =>
    apiJson("/api/secrets/models", { method: "POST", body: JSON.stringify({ service: "llm", overrides }) }),

  listJobs: () => apiJson("/api/jobs"),
  bootstrapDemo: () => apiJson("/api/jobs/bootstrap-demo", { method: "POST" }),
  createJob: (name) => apiJson("/api/jobs", { method: "POST", body: JSON.stringify({ name }) }),
  getJob: (jobId) => apiJson(`/api/jobs/${enc(jobId)}`),
  saveGraph: (jobId, graph) => apiJson(`/api/jobs/${enc(jobId)}/graph`, { method: "POST", body: JSON.stringify(graph) }),
  setInboxTarget: (jobId, nodeId) => apiJson(`/api/jobs/${enc(jobId)}/inbox-target/${enc(nodeId)}`, { method: "POST" }),

  // Node 01: Prompt Optimizer & Scene Decomposer
  optimizePrompt: (jobId, nodeId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/prompt/optimize`, { method: "POST", body: JSON.stringify(payload) }),
  decomposePrompt: (jobId, nodeId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/prompt/decompose`, { method: "POST", body: JSON.stringify(payload) }),
  savePrompt: (jobId, nodeId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/prompt/save`, { method: "POST", body: JSON.stringify(payload) }),

  // Node 02: Multi-Source Image (T2I + I2I + History)
  pasteImage: (jobId, nodeId, dataUrl, filename = "banana.png", autoCrop = true) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/image/paste`, {
      method: "POST",
      body: JSON.stringify({ data_url: dataUrl, filename, auto_crop: autoCrop }),
    }),
  uploadImage: (jobId, nodeId, file, autoCrop = true) => {
    const fd = new FormData();
    fd.append("file", file);
    return apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/image/upload?auto_crop=${autoCrop}`, { method: "POST", body: fd });
  },
  uploadRefImage: (jobId, nodeId, file) => {
    const fd = new FormData();
    fd.append("file", file);
    return apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/image/ref-upload`, { method: "POST", body: fd });
  },
  clearRefImage: (jobId, nodeId) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/image/ref-clear`, { method: "POST" }),
  selectImageHistory: (jobId, nodeId, file) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/image/select-history`, { method: "POST", body: JSON.stringify({ file }) }),
  generateImage: (jobId, nodeId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/image/generate`, { method: "POST", body: JSON.stringify(payload) }),

  // Node 03: Tripo 3D / Local Mesh / Resume
  runTripo: (jobId, nodeId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/tripo/run`, { method: "POST", body: JSON.stringify(payload) }),
  resumeTripo: (jobId, nodeId, taskId = null) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/tripo/resume`, { method: "POST", body: JSON.stringify({ task_id: taskId }) }),
  uploadMesh: (jobId, nodeId, file) => {
    const fd = new FormData();
    fd.append("file", file);
    return apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/tripo/upload`, { method: "POST", body: fd });
  },

  // Node 04: Blender + CoACD
  runBlender: (jobId, nodeId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/blender/process`, { method: "POST", body: JSON.stringify(payload) }),
  openBlenderGui: (jobId, nodeId) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/blender/open-gui`, { method: "POST" }),

  // Node 05: Multi-Object MuJoCo Scene
  buildMujocoScene: (jobId, nodeId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/mujoco/build`, { method: "POST", body: JSON.stringify(payload) }),
  verifyMujoco: (jobId, nodeId, target, nworld = 64) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/mujoco/verify`, {
      method: "POST",
      body: JSON.stringify({ target, nworld }),
    }),
  openMujocoViewer: (jobId, nodeId, target = "win") =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/mujoco/open-viewer?target=${enc(target)}`, { method: "POST" }),
  startMujocoStudio: (jobId, nodeId, target = "win") =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/mujoco/studio/start?target=${enc(target)}`, { method: "POST" }),
  stopMujocoStudio: () => apiJson("/api/mujoco/studio/stop", { method: "POST" }),

  // Node 06: Dual-Side Export
  exportScene: (jobId, nodeId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/nodes/${enc(nodeId)}/export`, { method: "POST", body: JSON.stringify(payload) }),
  zipUrl: (jobId, mujocoNodeId) => `/api/jobs/${enc(jobId)}/nodes/${enc(mujocoNodeId)}/export/zip`,

  // DAG Engine (Validate / Topological Run / Dynamic Fan-Out / Cancel)
  validateDag: (jobId, graph) =>
    apiJson(`/api/jobs/${enc(jobId)}/dag/validate`, { method: "POST", body: JSON.stringify({ graph }) }),
  runDag: (jobId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/dag/run`, { method: "POST", body: JSON.stringify(payload) }),
  runSceneFanout: (jobId, payload) =>
    apiJson(`/api/jobs/${enc(jobId)}/dag/fanout`, { method: "POST", body: JSON.stringify(payload) }),
  cancelDag: (jobId) =>
    apiJson(`/api/jobs/${enc(jobId)}/dag/cancel`, { method: "POST" }),
};

export function connectEventSocket(onMessage) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/events`);
  ws.onmessage = (ev) => {
    try {
      onMessage(JSON.parse(ev.data));
    } catch {}
  };
  ws.onclose = () => setTimeout(() => connectEventSocket(onMessage), 2000);
  return ws;
}

export function openSimSocket(jobId, nodeId, engine, nworld, handlers) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${location.host}/ws/sim/${enc(jobId)}/${enc(nodeId)}?engine=${enc(engine)}&nworld=${enc(nworld)}`;
  const ws = new WebSocket(url);
  ws.onmessage = (ev) => {
    try {
      handlers.onMessage?.(JSON.parse(ev.data));
    } catch {}
  };
  ws.onopen = () => handlers.onOpen?.();
  ws.onerror = (e) => handlers.onError?.(e);
  ws.onclose = () => handlers.onClose?.();
  return ws;
}

export function openNativeSimSocket(jobId, nodeId, width, height, handlers) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${location.host}/ws/native-sim/${enc(jobId)}/${enc(nodeId)}?width=${width}&height=${height}`;
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      try { handlers.onError?.(JSON.parse(ev.data).message); } catch {}
      return;
    }
    const buf = ev.data;
    const view = new DataView(buf);
    const metaLen = view.getUint32(0, true);
    const metaStr = new TextDecoder().decode(new Uint8Array(buf, 4, metaLen));
    const meta = JSON.parse(metaStr);
    const rgba = new Uint8ClampedArray(buf, 4 + metaLen);
    handlers.onFrame?.(meta, rgba);
  };
  ws.onopen = () => handlers.onOpen?.();
  ws.onclose = () => handlers.onClose?.();
  return ws;
}
