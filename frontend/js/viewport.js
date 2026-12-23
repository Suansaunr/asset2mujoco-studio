import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { createAxisGizmo } from "./widgets.js";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const HULL_PALETTE = [
  0xe87d0d, 0x4d8ce6, 0x72b84a, 0xe05a6d, 0xd4a838, 0x52b8b8, 0xa86ee0, 0xe86b3a,
];

function createBlenderGrid(size = 2.4, step = 0.1, majorEvery = 5) {
  const group = new THREE.Group();
  const half = size * 0.5;
  const count = Math.round(size / step);
  const minorPos = [];
  const majorPos = [];

  for (let i = -count / 2; i <= count / 2; i++) {
    const v = i * step;
    if (Math.abs(i) < 1e-6) continue;
    const arr = i % majorEvery === 0 ? majorPos : minorPos;
    arr.push(-half, v, 0, half, v, 0);
    arr.push(v, -half, 0, v, half, 0);
  }

  const minorGeo = new THREE.BufferGeometry();
  minorGeo.setAttribute("position", new THREE.Float32BufferAttribute(minorPos, 3));
  group.add(new THREE.LineSegments(minorGeo, new THREE.LineBasicMaterial({ color: 0x404040, transparent: true, opacity: 0.55 })));

  const majorGeo = new THREE.BufferGeometry();
  majorGeo.setAttribute("position", new THREE.Float32BufferAttribute(majorPos, 3));
  group.add(new THREE.LineSegments(majorGeo, new THREE.LineBasicMaterial({ color: 0x565656, transparent: true, opacity: 0.78 })));

  const xGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-half, 0, 0.0004), new THREE.Vector3(half, 0, 0.0004)]);
  const yGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, -half, 0.0004), new THREE.Vector3(0, half, 0.0004)]);
  group.add(new THREE.Line(xGeo, new THREE.LineBasicMaterial({ color: 0xd94b5a })));
  group.add(new THREE.Line(yGeo, new THREE.LineBasicMaterial({ color: 0x6cb545 })));

  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(size * 2.2, size * 2.2),
    new THREE.ShadowMaterial({ opacity: 0.28 })
  );
  floor.position.z = -0.0006;
  floor.receiveShadow = true;
  group.add(floor);
  return group;
}

function addStudioLights(scene) {
  const hemi = new THREE.HemisphereLight(0xf3f6fa, 0x3b3d42, 1.18);
  hemi.position.set(0, 0, 2);
  scene.add(hemi);

  const key = new THREE.DirectionalLight(0xfff8ee, 1.85);
  key.position.set(1.2, -1.3, 1.9);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.camera.near = 0.1;
  key.shadow.camera.far = 8;
  const d = 1.8;
  key.shadow.camera.left = -d;
  key.shadow.camera.right = d;
  key.shadow.camera.top = d;
  key.shadow.camera.bottom = -d;
  key.shadow.bias = -0.0008;
  scene.add(key);

  const rim = new THREE.DirectionalLight(0x9bc0ff, 0.65);
  rim.position.set(-1.3, 1.1, 0.9);
  scene.add(rim);
}

/**
 * Single shared WebGLRenderer with:
 * - Per-node isolated 3D asset cache (supports N independent Blender objects simultaneously)
 * - Multi-body MuJoCo Scene rendering (1..N objects in one scene, replicated across 1..64 Warp worlds)
 * - Dirty-flag On-Demand rendering (0% idle GPU drain even with 20 3D nodes on the infinite canvas)
 * - Viewport culling (off-screen & collapsed nodes skipped completely)
 * - Seamless Focus Mode (Single / Split / Quad)
 */
export class UnifiedStudioRenderer {
  constructor(canvasEl, stageEl, focusStageEl, focusOverlaysEl, focusGizmoSvgEl) {
    this.canvas = canvasEl;
    this.stageEl = stageEl;
    this.focusStageEl = focusStageEl;
    this.focusOverlaysEl = focusOverlaysEl;

    this.renderer = new THREE.WebGLRenderer({ canvas: canvasEl, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.autoClear = false;

    this.gltfLoader = new GLTFLoader();
    this.stlLoader = new STLLoader();

    // Per-Blender-node asset templates: blenderNodeId -> { visual, hulls, diag, centerZ, height }
    this.assetTemplates = new Map();

    this.solidMat = new THREE.MeshStandardMaterial({ color: 0xb6b6b6, roughness: 0.56, metalness: 0.06 });
    this.wireMat = new THREE.MeshBasicMaterial({ color: 0xd5d5d5, wireframe: true });
    this.ghostMat = new THREE.MeshStandardMaterial({
      color: 0xcccccc,
      roughness: 0.5,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    });

    this.viewMode = "canvas";
    this.suspended = false;
    this.dirtyFrames = 8; // On-demand render budget; 0 = 0 GPU draw calls!

    this.slots = new Map(); // nodeId -> slot

    // Focus Mode scenes
    this.focusLayout = "split";
    this.focusActiveMode = "preview";
    this.focusShading = "material";
    this.focusShowHulls = true;
    this.focusSyncCam = true;
    this.focusPreviewNodeId = null;
    this.focusPhysicsNodeId = null;
    this.focusPhysicsLabel = "WIN 4.2";

    this.focusPreviewScene = new THREE.Scene();
    this.focusPhysicsScene = new THREE.Scene();
    addStudioLights(this.focusPreviewScene);
    addStudioLights(this.focusPhysicsScene);
    this.focusPreviewScene.add(createBlenderGrid(2.4, 0.1, 5));
    this.focusPhysicsScene.add(createBlenderGrid(4.4, 0.1, 5));
    this.focusPreviewRoot = new THREE.Group();
    this.focusPreviewScene.add(this.focusPreviewRoot);
    this.focusPhysicsContainer = new THREE.Group();
    this.focusPhysicsScene.add(this.focusPhysicsContainer);
    this.focusWorlds = [];
    this.focusBodyMeta = [];

    this.focusPerspCam = new THREE.PerspectiveCamera(42, 1, 0.005, 50);
    this.focusPerspCam.up.set(0, 0, 1);
    this.focusPerspCam.position.set(0.42, -0.48, 0.34);

    this.focusRightCam = new THREE.PerspectiveCamera(42, 1, 0.005, 50);
    this.focusRightCam.up.set(0, 0, 1);
    this.focusRightCam.position.set(0.48, -0.54, 0.38);

    this.topCam = new THREE.OrthographicCamera(-0.28, 0.28, 0.28, -0.28, 0.005, 50);
    this.topCam.up.set(0, 1, 0);
    this.topCam.position.set(0, 0, 2.0);
    this.topCam.lookAt(0, 0, 0.08);

    this.frontCam = new THREE.OrthographicCamera(-0.28, 0.28, 0.28, -0.28, 0.005, 50);
    this.frontCam.up.set(0, 0, 1);
    this.frontCam.position.set(0, -2.0, 0.08);
    this.frontCam.lookAt(0, 0, 0.08);

    this.sideCam = new THREE.OrthographicCamera(-0.28, 0.28, 0.28, -0.28, 0.005, 50);
    this.sideCam.up.set(0, 0, 1);
    this.sideCam.position.set(2.0, 0, 0.08);
    this.sideCam.lookAt(0, 0, 0.08);

    this.focusControls = new OrbitControls(this.focusPerspCam, focusStageEl);
    this.focusControls.enableDamping = true;
    this.focusControls.dampingFactor = 0.08;
    this.focusControls.target.set(0, 0, 0.08);
    this.focusControls.addEventListener("change", () => this.markDirty(12));

    this.focusRightControls = new OrbitControls(this.focusRightCam, focusStageEl);
    this.focusRightControls.enableDamping = true;
    this.focusRightControls.dampingFactor = 0.08;
    this.focusRightControls.target.set(0, 0, 0.08);
    this.focusRightControls.enabled = false;
    this.focusRightControls.addEventListener("change", () => this.markDirty(12));

    this.gizmo = createAxisGizmo(focusGizmoSvgEl, (axis) => this.snapFocusView(axis));

    focusStageEl.addEventListener("pointerdown", (e) => {
      if (this.viewMode !== "focus") return;
      this.markDirty(18);
      if (this.focusLayout !== "split" || this.focusSyncCam) {
        this.focusControls.enabled = true;
        this.focusRightControls.enabled = false;
        return;
      }
      const rect = focusStageEl.getBoundingClientRect();
      const onRight = e.clientX - rect.left > rect.width * 0.5;
      this.focusControls.enabled = !onRight;
      this.focusRightControls.enabled = onRight;
    });

    window.addEventListener("resize", () => this.resize());
    this.resize();
    this.updateFocusOverlays();
    this._animate();
  }

  markDirty(frames = 4) {
    this.dirtyFrames = Math.max(this.dirtyFrames, frames);
  }

  resize() {
    const w = Math.max(1, this.stageEl.clientWidth);
    const h = Math.max(1, this.stageEl.clientHeight);
    this.renderer.setSize(w, h, false);
    this.markDirty(4);
  }

  setViewMode(mode) {
    this.viewMode = mode;
    this.resize();
    this.updateFocusOverlays();
    this.markDirty(8);
  }

  setSuspended(flag) {
    this.suspended = flag;
    this.markDirty(4);
  }

  clearAllTemplates() {
    this.assetTemplates.clear();
    this.markDirty(4);
  }

  // ---------- Load Per-Blender-Node Asset Template ----------
  async loadBlenderNodeAsset(blenderNodeId, blState) {
    const bust = `?t=${Date.now()}`;
    let visual = null;
    let hulls = null;
    let diag = 0.22;
    let centerZ = 0.07;
    let height = 0.14;

    const glbUrl = blState?.preview_glb_url;
    if (glbUrl) {
      try {
        const gltf = await this.gltfLoader.loadAsync(glbUrl + bust);
        const wrapper = new THREE.Group();
        const root = gltf.scene;
        root.rotation.x = Math.PI / 2;
        root.traverse((obj) => {
          if (obj.isMesh) {
            obj.castShadow = true;
            obj.receiveShadow = true;
            obj.userData.origMaterial = obj.material;
          }
        });
        wrapper.add(root);
        visual = wrapper;

        const box = new THREE.Box3().setFromObject(wrapper);
        const sz = new THREE.Vector3();
        const ctr = new THREE.Vector3();
        box.getSize(sz);
        box.getCenter(ctr);
        diag = Math.max(sz.length(), 0.08);
        centerZ = Math.max(ctr.z, 0.03);
        height = Math.max(sz.z, 0.01);
      } catch (err) {
        console.error(`Failed loading GLB for ${blenderNodeId}:`, err);
      }
    }

    const colList = blState?.collisions || [];
    if (colList.length > 0) {
      const hullsGroup = new THREE.Group();
      for (let i = 0; i < colList.length; i++) {
        try {
          const geom = await this.stlLoader.loadAsync(colList[i].url + bust);
          geom.computeVertexNormals();
          const color = HULL_PALETTE[i % HULL_PALETTE.length];
          const mat = new THREE.MeshStandardMaterial({
            color,
            roughness: 0.45,
            transparent: true,
            opacity: 0.30,
            side: THREE.DoubleSide,
            depthWrite: false,
          });
          const mesh = new THREE.Mesh(geom, mat);
          mesh.add(
            new THREE.LineSegments(
              new THREE.EdgesGeometry(geom, 24),
              new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.82 })
            )
          );
          hullsGroup.add(mesh);
        } catch (err) {
          console.warn("Failed collision STL:", colList[i].url, err);
        }
      }
      hulls = hullsGroup;
    }

    this.assetTemplates.set(blenderNodeId, { visual, hulls, diag, centerZ, height });

    // Refresh that Blender node's own preview slot
    const slot = this.slots.get(blenderNodeId);
    if (slot && slot.kind === "preview") {
      this._populatePreviewSlot(slot);
    }
    if (this.focusPreviewNodeId === blenderNodeId) {
      this._rebuildFocusPreview();
    }
    this.markDirty(6);
  }

  _cloneVisual(tpl) {
    if (!tpl?.visual) return null;
    const c = tpl.visual.clone(true);
    c.traverse((o) => {
      if (o.isMesh) o.userData.origMaterial = o.material;
    });
    return c;
  }

  // ---------- Register Embedded 3D Slot ----------
  registerSlot(nodeId, kind, domEl, opts = {}) {
    this.unregisterSlot(nodeId);

    const scene = new THREE.Scene();
    addStudioLights(scene);
    const grid = createBlenderGrid(kind === "physics" ? 3.4 : 1.6, 0.1, 5);
    scene.add(grid);

    const root = new THREE.Group();
    scene.add(root);

    const camera = new THREE.PerspectiveCamera(42, 1, 0.005, 50);
    camera.up.set(0, 0, 1);
    camera.position.set(0.32, -0.36, 0.25);

    const controls = new OrbitControls(camera, domEl);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enableZoom = false;
    controls.target.set(0, 0, 0.07);
    controls.addEventListener("change", () => this.markDirty(14));

    const onWheel = (e) => {
      if (e.altKey) {
        e.preventDefault();
        e.stopPropagation();
        const factor = e.deltaY > 0 ? 1.12 : 0.89;
        const offset = camera.position.clone().sub(controls.target).multiplyScalar(factor);
        camera.position.copy(controls.target).add(offset);
        controls.update();
        this.markDirty(6);
      }
    };
    domEl.addEventListener("wheel", onWheel, { passive: false });

    const onPointerDown = (e) => {
      if (e.button === 0 || e.button === 2) {
        e.stopPropagation();
        this.markDirty(18);
      }
    };
    domEl.addEventListener("pointerdown", onPointerDown);

    const slot = {
      nodeId,
      kind,
      domEl,
      scene,
      grid,
      root,
      camera,
      controls,
      shading: opts.shading || "material",
      showHulls: opts.showHulls !== false,
      visualGroup: null,
      hullsGroup: null,
      bbox: null,
      previewScaleGroup: null,
      // Physics multi-body state
      bodyMeta: [], // [{ body_name, source_node_id, pos, fixed }]
      worlds: [], // Array of { slotGroup, bodyGroups: Map<body_name, THREE.Group> }
      nworld: 1,
      cleanup: () => {
        domEl.removeEventListener("wheel", onWheel);
        domEl.removeEventListener("pointerdown", onPointerDown);
        controls.dispose();
      },
    };

    this.slots.set(nodeId, slot);
    if (kind === "preview") this._populatePreviewSlot(slot);
    this.markDirty(6);
    return slot;
  }

  unregisterSlot(nodeId) {
    const old = this.slots.get(nodeId);
    if (!old) return;
    old.cleanup?.();
    this.slots.delete(nodeId);
    this.markDirty(4);
  }

  // Live temporary scale preview on a Blender node when user drags Height scrubber before clicking Run!
  setPreviewTempHeight(blenderNodeId, targetHeight) {
    const slot = this.slots.get(blenderNodeId);
    const tpl = this.assetTemplates.get(blenderNodeId);
    if (!slot || !tpl || !slot.previewScaleGroup) return;
    const ratio = Math.max(0.05, Math.min(8.0, targetHeight / Math.max(tpl.height, 0.01)));
    slot.previewScaleGroup.scale.setScalar(ratio);
    this.markDirty(4);
  }

  setSlotShading(nodeId, shading) {
    const slot = this.slots.get(nodeId);
    if (!slot) return;
    slot.shading = shading;
    this._applySlotVisuals(slot);
    this.markDirty(4);
  }

  setSlotHulls(nodeId, show) {
    const slot = this.slots.get(nodeId);
    if (!slot) return;
    slot.showHulls = show;
    this._applySlotVisuals(slot);
    this.markDirty(4);
  }

  _populatePreviewSlot(slot) {
    slot.root.clear();
    slot.visualGroup = null;
    slot.hullsGroup = null;
    slot.bbox = null;

    const tpl = this.assetTemplates.get(slot.nodeId);
    if (!tpl) {
      this.markDirty(4);
      return;
    }

    const scaleGroup = new THREE.Group();
    slot.previewScaleGroup = scaleGroup;
    slot.root.add(scaleGroup);

    if (tpl.visual) {
      slot.visualGroup = this._cloneVisual(tpl);
      scaleGroup.add(slot.visualGroup);
      const box = new THREE.Box3().setFromObject(slot.visualGroup);
      slot.bbox = new THREE.Box3Helper(box, 0xe87d0d);
      scaleGroup.add(slot.bbox);
    }
    if (tpl.hulls) {
      slot.hullsGroup = tpl.hulls.clone(true);
      scaleGroup.add(slot.hullsGroup);
    }

    const d = tpl.diag * 2.25;
    slot.camera.position.set(d * 0.72, -d * 0.82, d * 0.56);
    slot.controls.target.set(0, 0, tpl.centerZ);
    slot.controls.update();
    this._applySlotVisuals(slot);
    this.markDirty(6);
  }

  // ---------- Multi-Object MuJoCo Scene Population ----------
  setPhysicsSlotScene(mjNodeId, bodyMetaList, nworld = 1) {
    const slot = this.slots.get(mjNodeId);
    if (!slot || slot.kind !== "physics") return;
    slot.bodyMeta = bodyMetaList || [];
    slot.nworld = Math.max(1, nworld);
    this._buildMultiBodyWorlds(slot.root, slot.worlds, slot.bodyMeta, slot.nworld, slot.shading, slot.showHulls);
    this._framePhysicsCamera(slot.camera, slot.controls, slot.bodyMeta, slot.nworld);

    if (this.focusPhysicsNodeId === mjNodeId) {
      this.focusBodyMeta = slot.bodyMeta;
      this._buildMultiBodyWorlds(this.focusPhysicsContainer, this.focusWorlds, this.focusBodyMeta, slot.nworld, this.focusShading, this.focusShowHulls);
      this._framePhysicsCamera(this.focusRightCam, this.focusRightControls, this.focusBodyMeta, slot.nworld);
    }
    this.markDirty(8);
  }

  _framePhysicsCamera(cam, controls, bodyMeta, nworld) {
    let span = 0.25;
    let centerZ = 0.08;
    if (nworld > 1) {
      const cols = Math.ceil(Math.sqrt(nworld));
      span = cols * 0.34;
    } else if (bodyMeta.length > 0) {
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, maxZ = 0.14;
      for (const b of bodyMeta) {
        const [x, y, z] = b.pos || [0, 0, 0.1];
        minX = Math.min(minX, x - 0.1);
        maxX = Math.max(maxX, x + 0.1);
        minY = Math.min(minY, y - 0.1);
        maxY = Math.max(maxY, y + 0.1);
        maxZ = Math.max(maxZ, z + 0.12);
      }
      span = Math.max(0.24, Math.hypot(maxX - minX, maxY - minY, maxZ));
      centerZ = maxZ * 0.42;
    }
    const dist = Math.max(0.45, span * 1.55);
    cam.position.set(dist * 0.72, -dist * 0.84, dist * 0.62);
    controls.target.set(0, 0, centerZ);
    controls.update();
  }

  _buildMultiBodyWorlds(container, worldsArr, bodyMeta, nworld, shading, showHulls) {
    container.clear();
    worldsArr.length = 0;

    const cols = Math.ceil(Math.sqrt(nworld));
    const rows = Math.ceil(nworld / cols);
    const spacing = bodyMeta.length > 1 ? 0.46 : 0.26;

    for (let w = 0; w < nworld; w++) {
      const slotGroup = new THREE.Group();
      if (nworld > 1) {
        const r = Math.floor(w / cols);
        const c = w % cols;
        slotGroup.position.set((c - (cols - 1) * 0.5) * spacing, (r - (rows - 1) * 0.5) * spacing, 0);
        if (w === 0) {
          const ring = new THREE.Mesh(
            new THREE.RingGeometry(0.09, 0.105, 32),
            new THREE.MeshBasicMaterial({ color: 0xe87d0d, side: THREE.DoubleSide })
          );
          ring.position.z = 0.001;
          slotGroup.add(ring);
        }
      }

      const bodyGroups = [];
      for (const bm of bodyMeta) {
        const bGroup = new THREE.Group();
        const [px, py, pz] = bm.pos || [0, 0, 0];
        bGroup.position.set(px, py, pz);

        const tpl = this.assetTemplates.get(bm.source_node_id);
        if (tpl?.visual) {
          const vis = this._cloneVisual(tpl);
          vis.userData.role = "visual";
          this._applyShadingToGroup(vis, shading);
          bGroup.add(vis);
        }
        if (tpl?.hulls && (nworld === 1 || w === 0)) {
          const h = tpl.hulls.clone(true);
          h.userData.role = "hulls";
          h.visible = shading === "collision" || showHulls;
          bGroup.add(h);
        }
        slotGroup.add(bGroup);
        bodyGroups.push(bGroup);
      }

      container.add(slotGroup);
      worldsArr.push({ slotGroup, bodyGroups });
    }
  }

  applySlotPhysicsPoses(mjNodeId, poses) {
    // poses shape: [nworld][nbody][7]
    if (!poses || poses.length === 0) return;

    const applyTo = (worldsArr, container, bodyMeta, shading, showHulls, cam, controls) => {
      if (worldsArr.length !== poses.length) {
        this._buildMultiBodyWorlds(container, worldsArr, bodyMeta, poses.length, shading, showHulls);
        if (cam && controls) this._framePhysicsCamera(cam, controls, bodyMeta, poses.length);
      }
      for (let w = 0; w < poses.length; w++) {
        const wObj = worldsArr[w];
        if (!wObj) continue;
        const wPoses = poses[w];
        for (let b = 0; b < wPoses.length && b < wObj.bodyGroups.length; b++) {
          const [px, py, pz, qw, qx, qy, qz] = wPoses[b];
          const grp = wObj.bodyGroups[b];
          grp.position.set(px, py, pz);
          grp.quaternion.set(qx, qy, qz, qw);
        }
      }
    };

    const slot = this.slots.get(mjNodeId);
    if (slot && slot.kind === "physics") {
      applyTo(slot.worlds, slot.root, slot.bodyMeta, slot.shading, slot.showHulls, slot.camera, slot.controls);
    }
    if (this.focusPhysicsNodeId === mjNodeId) {
      applyTo(this.focusWorlds, this.focusPhysicsContainer, this.focusBodyMeta, this.focusShading, this.focusShowHulls, this.focusRightCam, this.focusRightControls);
    }
    this.markDirty(2);
  }

  _applyShadingToGroup(group, shading) {
    if (!group) return;
    group.traverse((obj) => {
      if (!obj.isMesh) return;
      if (shading === "wire") obj.material = this.wireMat;
      else if (shading === "solid") obj.material = this.solidMat;
      else if (shading === "collision") obj.material = this.ghostMat;
      else obj.material = obj.userData.origMaterial || this.solidMat;
    });
  }

  _applySlotVisuals(slot) {
    if (slot.kind === "preview") {
      this._applyShadingToGroup(slot.visualGroup, slot.shading);
      if (slot.hullsGroup) slot.hullsGroup.visible = slot.shading === "collision" || slot.showHulls;
    } else {
      for (const w of slot.worlds) {
        for (const bg of w.bodyGroups) {
          for (const ch of bg.children) {
            if (ch.userData.role === "visual") this._applyShadingToGroup(ch, slot.shading);
            if (ch.userData.role === "hulls") ch.visible = slot.shading === "collision" || slot.showHulls;
          }
        }
      }
    }
  }

  // ---------- Focus Mode ----------
  setFocusTargets(previewNodeId, physicsNodeId, physicsLabel) {
    this.focusPreviewNodeId = previewNodeId;
    this.focusPhysicsNodeId = physicsNodeId;
    this.focusPhysicsLabel = physicsLabel || "WIN 4.2";
    this._rebuildFocusPreview();

    const pSlot = physicsNodeId ? this.slots.get(physicsNodeId) : null;
    if (pSlot) {
      this.focusBodyMeta = pSlot.bodyMeta;
      this._buildMultiBodyWorlds(this.focusPhysicsContainer, this.focusWorlds, this.focusBodyMeta, pSlot.nworld, this.focusShading, this.focusShowHulls);
      this._framePhysicsCamera(this.focusRightCam, this.focusRightControls, this.focusBodyMeta, pSlot.nworld);
    }
    this.updateFocusOverlays();
    this.markDirty(8);
  }

  _rebuildFocusPreview() {
    this.focusPreviewRoot.clear();
    const tpl = this.focusPreviewNodeId ? this.assetTemplates.get(this.focusPreviewNodeId) : Array.from(this.assetTemplates.values())[0];
    if (!tpl) return;
    this.focusPreviewVisual = this._cloneVisual(tpl);
    if (this.focusPreviewVisual) {
      this.focusPreviewRoot.add(this.focusPreviewVisual);
      this.focusPreviewRoot.add(new THREE.Box3Helper(new THREE.Box3().setFromObject(this.focusPreviewVisual), 0xe87d0d));
    }
    this.focusPreviewHulls = tpl.hulls ? tpl.hulls.clone(true) : null;
    if (this.focusPreviewHulls) this.focusPreviewRoot.add(this.focusPreviewHulls);

    const d = tpl.diag * 2.4;
    this.focusPerspCam.position.set(d * 0.72, -d * 0.82, d * 0.56);
    this.focusControls.target.set(0, 0, tpl.centerZ);
    this.focusControls.update();
    this._applyFocusShading();
  }

  _applyFocusShading() {
    this._applyShadingToGroup(this.focusPreviewVisual, this.focusShading);
    if (this.focusPreviewHulls) this.focusPreviewHulls.visible = this.focusShading === "collision" || this.focusShowHulls;
    for (const w of this.focusWorlds) {
      for (const bg of w.bodyGroups) {
        for (const ch of bg.children) {
          if (ch.userData.role === "visual") this._applyShadingToGroup(ch, this.focusShading);
          if (ch.userData.role === "hulls") ch.visible = this.focusShading === "collision" || this.focusShowHulls;
        }
      }
    }
    this.markDirty(4);
  }

  setFocusLayout(layout) {
    this.focusLayout = layout;
    if (layout !== "split") {
      this.focusControls.enabled = true;
      this.focusRightControls.enabled = false;
    }
    this.updateFocusOverlays();
    this.markDirty(6);
  }

  setFocusShading(sh) {
    this.focusShading = sh;
    this._applyFocusShading();
  }

  setFocusSyncCam(v) {
    this.focusSyncCam = v;
    if (v) {
      this.focusControls.enabled = true;
      this.focusRightControls.enabled = false;
    }
    this.markDirty(4);
  }

  resetFocusCamera() {
    this._rebuildFocusPreview();
    this._framePhysicsCamera(this.focusRightCam, this.focusRightControls, this.focusBodyMeta, this.focusWorlds.length || 1);
    this.markDirty(6);
  }

  snapFocusView(axisKey) {
    const t = this.focusControls.target.clone();
    const dist = Math.max(this.focusPerspCam.position.distanceTo(t), 0.25);
    const map = {
      x: new THREE.Vector3(1, 0, 0),
      "-x": new THREE.Vector3(-1, 0, 0),
      y: new THREE.Vector3(0, 1, 0),
      "-y": new THREE.Vector3(0, -1, 0),
      z: new THREE.Vector3(0, -0.001, 1).normalize(),
      "-z": new THREE.Vector3(0, 0.001, -1).normalize(),
    };
    this.focusPerspCam.position.copy(t).addScaledVector(map[axisKey] || new THREE.Vector3(0.7, -0.8, 0.55).normalize(), dist);
    this.focusControls.update();
    this.markDirty(8);
  }

  updateFocusOverlays() {
    if (this.focusLayout === "split") {
      this.focusOverlaysEl.innerHTML = `
        <div class="pane-divider-v"></div>
        <div class="pane-tag" style="bottom:54px;left:10px;">LEFT · BLENDER PREVIEW</div>
        <div class="pane-tag" style="bottom:54px;left:calc(50% + 10px);color:#f3a041;">RIGHT · MUJOCO SCENE (${this.focusPhysicsLabel})</div>
      `;
    } else if (this.focusLayout === "quad") {
      this.focusOverlaysEl.innerHTML = `
        <div class="pane-divider-v"></div>
        <div class="pane-divider-h"></div>
        <div class="pane-tag" style="bottom:calc(50% + 8px);left:10px;">Top Ortho (+Z)</div>
        <div class="pane-tag" style="bottom:calc(50% + 8px);left:calc(50% + 10px);color:#f3a041;">User Persp</div>
        <div class="pane-tag" style="bottom:54px;left:10px;">Front Ortho (-Y)</div>
        <div class="pane-tag" style="bottom:54px;left:calc(50% + 10px);">Right Ortho (+X)</div>
      `;
    } else {
      this.focusOverlaysEl.innerHTML = "";
    }
  }

  _renderSubRect(scene, camera, vx, vy, vw, vh, sx, sy, sw, sh, bgHex) {
    if (sw <= 1 || sh <= 1 || vw <= 1 || vh <= 1) return;
    const aspect = vw / vh;
    if (camera.isPerspectiveCamera) {
      camera.aspect = aspect;
    } else if (camera.isOrthographicCamera) {
      const dist = camera.position.distanceTo(this.focusControls.target);
      const fh = Math.max(0.22, dist * 0.72);
      camera.left = (-fh * aspect) / 2;
      camera.right = (fh * aspect) / 2;
      camera.top = fh / 2;
      camera.bottom = -fh / 2;
    }
    camera.updateProjectionMatrix();
    this.renderer.setViewport(vx, vy, vw, vh);
    this.renderer.setScissor(sx, sy, sw, sh);
    this.renderer.setScissorTest(true);
    this.renderer.setClearColor(bgHex, 1);
    this.renderer.clear(true, true, true);
    this.renderer.render(scene, camera);
  }

  _animate() {
    requestAnimationFrame(() => this._animate());

    // On-demand rendering: skip WebGL completely when idle!
    if (this.dirtyFrames <= 0) return;
    this.dirtyFrames -= 1;

    this.renderer.setScissorTest(false);
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.clear(true, true, true);
    if (this.suspended) return;

    const stageRect = this.stageEl.getBoundingClientRect();

    if (this.viewMode === "canvas") {
      for (const slot of this.slots.values()) {
        if (!slot.domEl.isConnected) continue;
        const r = slot.domEl.getBoundingClientRect();
        if (r.width < 12 || r.height < 12) continue;

        // Viewport culling: skip off-screen nodes completely
        const clipL = Math.max(r.left, stageRect.left);
        const clipR = Math.min(r.right, stageRect.right);
        const clipT = Math.max(r.top, stageRect.top);
        const clipB = Math.min(r.bottom, stageRect.bottom);
        const sw = clipR - clipL;
        const sh = clipB - clipT;
        if (sw <= 2 || sh <= 2) continue;

        slot.controls.update();
        const vx = r.left - stageRect.left;
        const vy = stageRect.bottom - r.bottom;
        const sx = clipL - stageRect.left;
        const sy = stageRect.bottom - clipB;
        this._renderSubRect(slot.scene, slot.camera, vx, vy, r.width, r.height, sx, sy, sw, sh, slot.kind === "physics" ? 0x26292e : 0x2d2d2d);
      }
      return;
    }

    const fr = this.focusStageEl.getBoundingClientRect();
    if (fr.width < 10 || fr.height < 10) return;
    const ox = fr.left - stageRect.left;
    const oy = stageRect.bottom - fr.bottom;
    const FW = fr.width;
    const FH = fr.height;

    this.focusControls.update();
    if (this.focusLayout === "split") {
      if (this.focusSyncCam) {
        this.focusRightCam.position.copy(this.focusPerspCam.position);
        this.focusRightCam.quaternion.copy(this.focusPerspCam.quaternion);
        this.focusRightControls.target.copy(this.focusControls.target);
      } else {
        this.focusRightControls.update();
      }
    }

    const primary = this.focusActiveMode === "physics" ? this.focusPhysicsScene : this.focusPreviewScene;
    if (this.focusLayout === "single") {
      this._renderSubRect(primary, this.focusPerspCam, ox, oy, FW, FH, ox, oy, FW, FH, 0x2c2c2c);
    } else if (this.focusLayout === "split") {
      const half = Math.floor(FW * 0.5);
      this._renderSubRect(this.focusPreviewScene, this.focusPerspCam, ox, oy, half, FH, ox, oy, half, FH, 0x2d2d2d);
      this._renderSubRect(this.focusPhysicsScene, this.focusRightCam, ox + half, oy, FW - half, FH, ox + half, oy, FW - half, FH, 0x26292e);
    } else if (this.focusLayout === "quad") {
      const hw = Math.floor(FW * 0.5);
      const hh = Math.floor(FH * 0.5);
      this._renderSubRect(primary, this.topCam, ox, oy + hh, hw, FH - hh, ox, oy + hh, hw, FH - hh, 0x2b2b2b);
      this._renderSubRect(primary, this.focusPerspCam, ox + hw, oy + hh, FW - hw, FH - hh, ox + hw, oy + hh, FW - hw, FH - hh, 0x2d2d2d);
      this._renderSubRect(primary, this.frontCam, ox, oy, hw, hh, ox, oy, hw, hh, 0x2b2b2b);
      this._renderSubRect(primary, this.sideCam, ox + hw, oy, FW - hw, hh, ox + hw, oy, FW - hw, hh, 0x2b2b2b);
    }
    this.gizmo.update(this.focusPerspCam);
  }
}
