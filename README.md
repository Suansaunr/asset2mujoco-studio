# Asset2MuJoCo Studio (`v0.3`)

An infinite-canvas, Blender Geometry Nodes–style web pipeline for turning **prompts / images / raw 3D meshes** into **simulation-ready MuJoCo 4.2 multi-object scenes** — integrating **DeepSeek Prompt Optimization**, **Multi-source Image Generation**, **Tripo3D v3**, **Headless Blender 5.2 normalization**, **CoACD convex decomposition**, **Official MuJoCo Studio** live inspection, and **WSL2 MuJoCo-Warp (CUDA)** parallel drop verification.

> **Status**: Active personal engineering project (`v0.3`). Built for rapid 3D simulation asset curation, multi-provider AI generation, DAG concurrency orchestration, non-convex collision verification, and dual-side Windows + WSL2 MuJoCo asset deployment.

---

## Visual Overview

### Multi-Object DAG Canvas (Ceramic Mug + 4-Leg Mini Table)
Multiple independent `04 · Blender + CoACD` branches plug into a single `05 · MuJoCo Scene Preview` multi-input socket to assemble, stack, and simulate unified MJCF scenes in real time:

![Multi-Object DAG Canvas](docs/images/multi_object_dag.png)

### Embedded Official DeepMind MuJoCo 4.2 Studio (60 FPS)
Switch any `05 · MuJoCo` node between **Lightweight Three.js**, **Native OpenGL Stream** (contact force arrows & hull transparency), and **Official MuJoCo 4.2 Studio** embedded directly inside the canvas via a same-origin COOP/COEP HTTP + WebSocket proxy:

![Official MuJoCo Studio Embedded in Node Canvas](docs/images/official_mujoco_studio.png)

<details>
<summary>More screenshots: CoACD Convex Hulls Split Viewport &amp; WSL2 Warp ×16 GPU Parallel Drop</summary>

#### CoACD Convex Hull Inspection (10 Convex Parts Preserving Concave Mug Handle)
![CoACD Split Viewport](docs/images/coacd_split_viewport.png)

#### Dual-Side Physics: Windows MuJoCo 4.2 + WSL2 MuJoCo-Warp (CUDA ×16 / ×64 Parallel Rollout)
![WSL2 Warp Parallel Drop](docs/images/wsl2_warp_parallel.png)

</details>

---

## Pipeline Architecture

```mermaid
flowchart LR
    N1["01 · Prompt Optimizer<br/>DeepSeek / OpenAI-compatible"] --> N2["02 · Image Source<br/>Manual Paste / Local Diffusers /<br/>ComfyUI / OpenAI Image API"]
    N2 --> N3["03 · Tripo 3D<br/>Tripo v3 API / Local GLB·OBJ·STL /<br/>Procedural Concave Presets"]
    N3 --> N4A["04 · Blender 5.2 + CoACD<br/>Z-up · Metric Scale · z=0 ·<br/>Albedo Extract · Convex Hulls"]
    N3B["03 · Tripo 3D (Object B)"] --> N4B["04 · Blender 5.2 + CoACD<br/>(Branch B)"]
    N4A --> N5["05 · MuJoCo Scene Preview<br/>Multi-Input Unified MJCF<br/>Three.js / Native GL / Official Studio"]
    N4B --> N5
    N5 --> N6["06 · Dual-Side Export<br/>Windows Library / WSL2 ext4 / ZIP<br/>+ Automated MjModel Check"]
```

---

## Key Features (`v0.2`)

- **Blender-Style Infinite Node Canvas**:
  - Pan, zoom, minimap, right-click / `Shift+A` node creation, drag-to-connect Bezier wires, right-click wire disconnect, per-node isolated workspace artifacts (`workspace/jobs/<job>/<node_id>/`).
- **01 · Prompt Optimizer**:
  - Real DeepSeek / OpenAI-compatible LLM rewriting tailored for 3D generation (clean product studio lighting, orthographic/3-4 views, isolated white/transparent background).
- **02 · Image Source (Flexible Backends)**:
  - Manual clipboard paste (`Ctrl+V`) / inbox directory watcher for web generators (e.g., Banana 3), local Diffusers subprocess (auto-exits to release 8 GB VRAM), ComfyUI HTTP API (with `/free`), OpenAI-compatible Image API, or local image upload.
  - Built-in auto-crop & square padding to improve downstream Image-to-3D geometry quality.
- **03 · Tripo 3D**:
  - Real Tripo3D v3 API (`/v3/files` → `/v3/generation/image-to-model` → `/v3/tasks/{id}`), local `.glb` / `.obj` / `.stl` import, and zero-cost non-convex procedural test meshes (`Ceramic Mug`, `Industrial U-Bracket`, `4-Leg Mini Table`).
- **04 · Headless Blender 5.2 + CoACD**:
  - Runs headless `blender -b --python blender_script.py` to normalize glTF `Y-up → Z-up`, rescale to physical target height (meters), center XY and snap bottom to `z = 0`, optionally decimate, extract PBR `albedo.png`, export `visual.obj` / `normalized.glb` / `asset.blend`, and render a reference preview.
  - Runs **CoACD** convex decomposition into `collisions/part_*.stl` so concave objects (mug handles, bowls, table legs) keep accurate physical collision geometry.
- **05 · Multi-Object MuJoCo 4.2 Scene Preview (3 Modes)**:
  - **Multi-Input Scene Builder**: Plug multiple `04 · Blender` nodes into one `05 · MuJoCo` node; configure per-object `(x, y, z)`, mass, friction, fixed-base toggle, auto-stacking, or grid layout into a unified `scene.xml` / `model.xml` (`group=1` visual mesh, `group=3` CoACD collision hulls).
  - **Mode 1 — Lightweight 3D (Three.js)**: On-demand dirty-flag WebGL viewport streaming transforms from **Windows MuJoCo 4.2** or **WSL2 MuJoCo-Warp (CUDA ×1 / ×16 / ×64 parallel rollout)**.
  - **Mode 2 — Native OpenGL Render**: Binary WebSocket JPEG stream directly from MuJoCo offscreen renderer with live interactive orbit, hull transparency, and contact force arrows.
  - **Mode 3 — Official MuJoCo Studio**: Launches `mujoco-studio` and embeds its WebAssembly viewer inside the canvas node via a pooled same-origin COOP/COEP HTTP + WebSocket proxy.
- **06 · Dual-Side Export**:
  - Export clean MJCF asset bundles to a Windows local library, a WSL2 `ext4` library (with LF line-ending normalization and automated WSL2 `MjModel` compile verification), or a portable `.zip`.
- **8 GB Consumer GPU Friendly**:
  - Automatic GPU stream mutex prevents concurrent VRAM exhaustion between local image generation, Native OpenGL streaming, WSL2 Warp CUDA rollouts, and Official MuJoCo Studio.

---

## Project Structure

```text
banana-tripo-mujoco-studio/
├── backend/
│   ├── main.py                     # FastAPI server, DAG node endpoints, WS physics streams & Studio proxy
│   ├── config.py                   # Toolchain detection & .env loader
│   ├── node_store.py               # Per-node job state & graph persistence
│   ├── secrets_store.py            # Local gitignored API key store (workspace/secrets.json)
│   ├── exporter.py                 # Windows / WSL2 ext4 / ZIP MJCF bundle exporter
│   ├── processors/
│   │   ├── blender_script.py       # Headless Blender bpy normalization & texture extraction
│   │   ├── demo_assets.py          # Procedural non-convex GLB generators for offline testing
│   │   ├── mesh_processor.py       # Blender subprocess orchestration + CoACD convex decomposition
│   │   └── mjcf_builder.py         # Single- & multi-object MuJoCo XML generator
│   ├── engine/
│   │   ├── dag.py                  # Kahn topological sort, wave grouping & cycle detection
│   │   ├── scheduler.py            # Heterogeneous asyncio.Semaphore pools (API / CPU / GPU)
│   │   ├── cache.py                # Chained SHA-256 content-hash vertical & horizontal cache
│   │   └── runner.py               # Graph-wide DAG runner & Dynamic Scene Fan-Out / Barrier Join
│   ├── providers/
│   │   ├── http_client.py          # Unified retry/backoff & local proxy-bypass HTTP gateway
│   │   ├── connectivity.py         # Zero-cost API credential, balance & live /models testers
│   │   ├── prompt_provider.py      # DeepSeek / DashScope Qwen prompt optimizer & scene decomposer
│   │   ├── image_provider.py       # Unified T2I/I2I adapter (Qwen / Seedream / Gemini / ComfyUI / Diffusers)
│   │   └── tripo_provider.py       # Hardened Tripo3D v3 client (H/P series, multiview & task resume)
│   └── workers/
│       ├── local_img_worker.py     # Isolated VRAM-releasing Diffusers T2I & I2I worker
│       ├── mujoco_win_worker.py    # Windows MuJoCo 4.2 verify / live WS / Native GL render worker
│       ├── mujoco_wsl_worker.py    # WSL2 MuJoCo-Warp CUDA parallel rollout worker
│       └── mujoco_studio_worker.py # Official DeepMind mujoco-studio launcher (with StepControl + App UI)
├── tests/
│   └── test_dag_engine.py          # Unit tests for DAG topology, cycle detection, resource pools & cache
├── frontend/
│   ├── index.html                  # Studio shell & API Keys modal
│   ├── styles/blender.css          # Blender-inspired dark UI theme
│   ├── js/
│   │   ├── app.js                  # Node graph controller, inspectors & dual-side UI logic
│   │   ├── canvas_graph.js         # Infinite canvas pan/zoom/Bezier wires/minimap
│   │   ├── viewport.js             # Three.js Z-up viewport + instanced Warp ×N renderer
│   │   ├── widgets.js              # Blender-style drag-scrub numeric widgets
│   │   └── api.js                  # REST & WebSocket client helpers
│   └── vendor/
│       └── package.json            # Three.js frontend dependency
├── docs/images/                    # README screenshots
├── .env.example                    # Local toolchain path template
├── requirements.txt                # Backend Python dependencies
├── start_studio.bat                # Windows one-click launcher
└── start_studio.ps1                # PowerShell launcher
```

---

## Quickstart

### 1. Prerequisites
- **Python 3.11+** (tested on Python 3.13 on Windows & Python 3.12 on WSL2 Ubuntu 24.04)
- **Node.js 18+** (only needed once to install Three.js into `frontend/vendor/`)
- **Blender 4.x / 5.x** (tested with Blender 5.2.4 LTS)
- **MuJoCo >= 4.2.0** (in a dedicated venv or the same venv; optional `mujoco-studio` for embedded Official Studio mode)
- *(Optional)* **WSL2 + CUDA GPU + `mujoco-warp`** for `×16 / ×64` parallel GPU rollout verification

### 2. Install Backend & Frontend Dependencies

```powershell
# 1. Create and activate an isolated backend virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Install Three.js for the local WebGL viewport
cd frontend\vendor
npm install
cd ..\..
```

### 3. Configure Local Toolchain Paths

Copy `.env.example` to `.env` and point it to your local Blender and MuJoCo Python environments (`.env` is gitignored):

```powershell
Copy-Item .env.example .env
```

Example `.env`:
```dotenv
STUDIO_BLENDER_PATH=C:\Program Files\Blender Foundation\Blender 5.2\blender.exe
STUDIO_WIN_MUJOCO_PYTHON=C:\path\to\mujoco_env\.venv\Scripts\python.exe
STUDIO_WSL_DISTRO=Ubuntu-24.04
STUDIO_WSL_MUJOCO_PYTHON=/home/<your-user>/mujoco_env/.venv/bin/python
STUDIO_WIN_EXPORT_ROOT=./workspace/exports
STUDIO_WSL_EXPORT_ROOT=~/mujoco_assets
```

### 4. Launch Studio

```powershell
.\start_studio.ps1
# or double-click start_studio.bat
```

Open `http://127.0.0.1:8765` in your browser.
Click **`API Keys`** in the top toolbar to optionally configure DeepSeek, Tripo3D v3, or local image model credentials (saved locally to gitignored `workspace/secrets.json`). Even without any API keys, you can run the full pipeline immediately using the built-in procedural non-convex presets (`Ceramic Mug`, `4-Leg Mini Table`).

---

## Roadmap

- [x] **v0.1**: Core single-object pipeline (Image → Tripo / Demo GLB → Headless Blender 5.2 → CoACD → MuJoCo 4.2 preview & WSL2 Warp verification).
- [x] **v0.2**: Infinite node canvas with true multi-object DAG composition, 3-mode MuJoCo viewer (Three.js / Native OpenGL / Embedded Official MuJoCo Studio), DeepSeek + Tripo v3 real API integration, dual-side export, and `.env` externalization.
- [x] **v0.3 — Production DAG Engine, Multi-Provider T2I/I2I & Caching**:
  - Kahn topological sort + cycle detection + live resource pool telemetry (`API(4) / CPU(2) / GPU(1)`).
  - Dynamic Scene Fan-Out (`01 · Scene Decompose`) & Barrier Join (`skip_failed` / `fail_fast`) with vertical + horizontal SHA-256 content-hash caching.
  - Unified API gateway with exponential backoff, zero-cost credential testing & live `/models` discovery, Alibaba DashScope Qwen / DeepSeek / Volcengine Seedream / Gemini / Tripo3D v3 (H/P series + task resume), true PNG albedo normalization & 35k-tri auto-decimation guard, plus live Official MuJoCo Studio physics stepping (`StepControl` + `SimHistory` + `App`).
  - Unit test suite (`python -m unittest discover -s tests`).
- [ ] **v0.4 — Asset QC Gate, Interactive 3D Gizmos & Multi-Format Export**:
  - `04.5 · Asset QC Gate`: automated watertightness, manifold/debris, polygon/texture/scale & MuJoCo penetration checks with closed-loop `Auto-Fix`.
  - Blender/UE-style 3D `TransformControls` gizmo placement + collision-free tabletop layout solver & Domain Randomization.
  - Articulated joint / grasp-site authoring + unified **MJCF / URDF / OpenUSD (`.usda`)** export.

---

## License

[MIT](LICENSE)
