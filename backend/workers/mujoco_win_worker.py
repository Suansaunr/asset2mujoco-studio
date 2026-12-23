"""Host MuJoCo 4.2.0 Multi-Body Worker (verify, pose stream, native OpenGL stream, desktop viewer)."""
from __future__ import annotations

import argparse
import json
import math
import queue
import struct
import sys
import threading
import time
import zlib
from pathlib import Path

import mujoco
import numpy as np


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _discover_bodies(model: mujoco.MjModel) -> list[tuple[str, int]]:
    out = []
    for bid in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        if name.startswith("obj_") or name == "asset_body":
            out.append((name, bid))
    if not out and model.nbody > 1:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 1) or "body_1"
        out.append((name, 1))
    return out


def _free_joint_addrs(model: mujoco.MjModel) -> list[tuple[int, int]]:
    """Returns list of (qpos_adr, dof_adr) for every freejoint in the scene."""
    addrs = []
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            addrs.append((int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])))
    return addrs


def _write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _render_offscreen(model: mujoco.MjModel, data: mujoco.MjData, bodies: list[tuple[str, int]], out_png: Path) -> bool:
    try:
        renderer = mujoco.Renderer(model, height=360, width=480)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        pts = np.array([data.xpos[bid] for _, bid in bodies]) if bodies else np.array([[0.0, 0.0, 0.08]])
        center = pts.mean(axis=0)
        span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) if len(pts) > 1 else 0.16
        cam.lookat[:] = center
        cam.distance = max(0.45, span * 2.2)
        cam.elevation = -25.0
        cam.azimuth = 132.0

        opt = mujoco.MjvOption()
        opt.geomgroup[0] = 1
        opt.geomgroup[1] = 1

        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = renderer.render()
        renderer.close()
        _write_png_rgb(out_png, rgb)
        return out_png.exists()
    except Exception as exc:
        _emit({"type": "warn", "message": f"Offscreen render skipped: {exc}"})
        return False


def run_verify(xml_path: Path, out_png: Path | None) -> None:
    t0 = time.perf_counter()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    bodies = _discover_bodies(model)

    mujoco.mj_forward(model, data)
    n_steps = int(round(1.5 / max(model.opt.timestep, 1e-4)))
    max_pen = 0.0
    max_contacts = 0
    nan_detected = False

    t1 = time.perf_counter()
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            nan_detected = True
            break
        if data.ncon > max_contacts:
            max_contacts = int(data.ncon)
        for ci in range(data.ncon):
            dist = float(data.contact[ci].dist)
            if dist < 0 and -dist > max_pen:
                max_pen = -dist
    sim_ms = (time.perf_counter() - t1) * 1000.0

    offscreen_ok = False
    if out_png is not None and not nan_detected:
        offscreen_ok = _render_offscreen(model, data, bodies, out_png)

    settled = {name: [round(float(v), 5) for v in data.xpos[bid]] for name, bid in bodies}
    first_pos = list(settled.values())[0] if settled else [0.0, 0.0, 0.0]

    result = {
        "ok": not nan_detected,
        "engine": f"Windows MuJoCo {mujoco.__version__}",
        "body_count": len(bodies),
        "compile_ms": round(compile_ms, 2),
        "sim_steps": n_steps,
        "sim_wall_ms": round(sim_ms, 2),
        "steps_per_sec": round(n_steps / max(sim_ms / 1000.0, 1e-6), 1),
        "nan_detected": nan_detected,
        "max_contacts": max_contacts,
        "max_penetration_mm": round(max_pen * 1000.0, 3),
        "settled_pos": first_pos,
        "settled_bodies": settled,
        "offscreen_rendered": offscreen_ok,
    }
    _emit({"type": "verify_result", "result": result})


def run_stream(xml_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    bodies = _discover_bodies(model)
    free_addrs = _free_joint_addrs(model)

    cmd_q: queue.Queue[dict] = queue.Queue()

    def stdin_reader() -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                cmd_q.put(json.loads(line))
            except Exception:
                pass
        cmd_q.put({"cmd": "quit"})

    threading.Thread(target=stdin_reader, daemon=True).start()

    playing = True
    target_fps = 50.0
    frame_dt = 1.0 / target_fps
    substeps = max(1, int(round(frame_dt / max(model.opt.timestep, 1e-4))))
    rng = np.random.default_rng()

    mujoco.mj_forward(model, data)
    _emit({
        "type": "ready",
        "engine": f"Windows MuJoCo {mujoco.__version__}",
        "nworld": 1,
        "bodies": [name for name, _ in bodies],
        "timestep": float(model.opt.timestep),
    })

    def send_frame(step_ms: float) -> None:
        world0_bodies = []
        for _, bid in bodies:
            p = data.xpos[bid]
            q = data.xquat[bid]
            world0_bodies.append([
                round(float(p[0]), 5),
                round(float(p[1]), 5),
                round(float(p[2]), 5),
                round(float(q[0]), 5),
                round(float(q[1]), 5),
                round(float(q[2]), 5),
                round(float(q[3]), 5),
            ])
        _emit({
            "type": "frame",
            "nworld": 1,
            "bodies": [name for name, _ in bodies],
            "sim_time": round(float(data.time), 4),
            "poses": [world0_bodies],  # shape: [nworld][nbody][7]
            "contacts": int(data.ncon),
            "nan_count": 0 if np.all(np.isfinite(data.qpos)) else 1,
            "step_ms": round(step_ms, 2),
        })

    send_frame(0.0)

    while True:
        loop_t0 = time.perf_counter()
        step_once = False

        while not cmd_q.empty():
            msg = cmd_q.get_nowait()
            cmd = msg.get("cmd")
            if cmd == "quit":
                return
            elif cmd == "pause":
                playing = False
            elif cmd == "play":
                playing = True
            elif cmd == "step":
                playing = False
                step_once = True
            elif cmd == "reset":
                mujoco.mj_resetData(model, data)
                if msg.get("random_tilt"):
                    for qadr, _ in free_addrs:
                        angle = rng.uniform(0.15, 0.55)
                        axis = rng.normal(size=3)
                        axis[2] *= 0.3
                        axis /= np.linalg.norm(axis) + 1e-8
                        data.qpos[qadr + 3 : qadr + 7] = [math.cos(angle / 2), *(axis * math.sin(angle / 2))]
                mujoco.mj_forward(model, data)
                send_frame(0.0)
            elif cmd == "impulse":
                for _, dadr in free_addrs:
                    data.qvel[dadr + 0] += float(rng.uniform(-0.7, 0.7))
                    data.qvel[dadr + 1] += float(rng.uniform(-0.7, 0.7))
                    data.qvel[dadr + 2] += float(rng.uniform(0.6, 1.3))
                    data.qvel[dadr + 3 : dadr + 6] += rng.uniform(-3.0, 3.0, size=3)

        if playing or step_once:
            t_sim = time.perf_counter()
            for _ in range(substeps if playing else 1):
                mujoco.mj_step(model, data)
            step_ms = (time.perf_counter() - t_sim) * 1000.0
            send_frame(step_ms)

        elapsed = time.perf_counter() - loop_t0
        sleep_s = frame_dt - elapsed
        if sleep_s > 0.001:
            time.sleep(sleep_s)


def run_native_stream(xml_path: Path, width: int = 480, height: int = 320) -> None:
    """Streams real MuJoCo 4.2.0 Native OpenGL RGBA frames + telemetry over binary stdout.

    Frame wire format:
      [4B magic b'MJFR'][4B u32 meta_len][meta JSON utf-8][4B u32 rgba_len][RGBA bytes]
    """
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    bodies = _discover_bodies(model)
    free_addrs = _free_joint_addrs(model)

    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    mujoco.mj_forward(model, data)

    pts = np.array([data.xpos[bid] for _, bid in bodies]) if bodies else np.array([[0.0, 0.0, 0.08]])
    center = pts.mean(axis=0)
    span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) if len(pts) > 1 else 0.16
    cam.lookat[:] = center
    cam.distance = max(0.45, span * 2.15)
    cam.elevation = -26.0
    cam.azimuth = 132.0

    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1

    cmd_q: queue.Queue[dict] = queue.Queue()

    def stdin_reader() -> None:
        for raw_line in sys.stdin.buffer:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            try:
                cmd_q.put(json.loads(line))
            except Exception:
                pass
        cmd_q.put({"cmd": "quit"})

    threading.Thread(target=stdin_reader, daemon=True).start()

    playing = True
    target_fps = 24.0
    frame_dt = 1.0 / target_fps
    substeps = max(1, int(round(frame_dt / max(model.opt.timestep, 1e-4))))
    rng = np.random.default_rng()
    out_buf = sys.stdout.buffer

    def emit_native_frame(step_ms: float) -> None:
        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = renderer.render()  # H x W x 3 uint8
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[:, :, :3] = rgb
        rgba[:, :, 3] = 255
        rgba_bytes = rgba.tobytes()

        meta = {
            "w": width,
            "h": height,
            "sim_time": round(float(data.time), 4),
            "contacts": int(data.ncon),
            "step_ms": round(step_ms, 2),
            "engine": f"Native OpenGL MuJoCo {mujoco.__version__}",
        }
        meta_bytes = json.dumps(meta).encode("utf-8")
        packet = (
            b"MJFR"
            + struct.pack("<I", len(meta_bytes))
            + meta_bytes
            + struct.pack("<I", len(rgba_bytes))
            + rgba_bytes
        )
        out_buf.write(packet)
        out_buf.flush()

    emit_native_frame(0.0)
    needs_render = False

    try:
        while True:
            t0 = time.perf_counter()
            step_once = False

            while not cmd_q.empty():
                msg = cmd_q.get_nowait()
                cmd = msg.get("cmd")
                if cmd == "quit":
                    return
                elif cmd == "pause":
                    playing = False
                elif cmd == "play":
                    playing = True
                elif cmd == "step":
                    playing = False
                    step_once = True
                elif cmd == "reset":
                    mujoco.mj_resetData(model, data)
                    if msg.get("random_tilt"):
                        for qadr, _ in free_addrs:
                            angle = rng.uniform(0.15, 0.55)
                            axis = rng.normal(size=3)
                            axis[2] *= 0.3
                            axis /= np.linalg.norm(axis) + 1e-8
                            data.qpos[qadr + 3 : qadr + 7] = [math.cos(angle / 2), *(axis * math.sin(angle / 2))]
                    mujoco.mj_forward(model, data)
                    needs_render = True
                elif cmd == "impulse":
                    for _, dadr in free_addrs:
                        data.qvel[dadr + 0] += float(rng.uniform(-0.7, 0.7))
                        data.qvel[dadr + 1] += float(rng.uniform(-0.7, 0.7))
                        data.qvel[dadr + 2] += float(rng.uniform(0.6, 1.3))
                        data.qvel[dadr + 3 : dadr + 6] += rng.uniform(-3.0, 3.0, size=3)
                    needs_render = True
                elif cmd == "orbit":
                    cam.azimuth = (cam.azimuth - float(msg.get("dx", 0.0)) * 0.45) % 360.0
                    cam.elevation = max(-89.0, min(89.0, cam.elevation - float(msg.get("dy", 0.0)) * 0.45))
                    needs_render = True
                elif cmd == "zoom":
                    factor = float(msg.get("factor", 1.0))
                    cam.distance = max(0.08, min(6.0, cam.distance * factor))
                    needs_render = True
                elif cmd == "opt":
                    if "hulls" in msg:
                        opt.geomgroup[0] = 1 if msg["hulls"] else 0
                    if "contact_force" in msg:
                        flag = 1 if msg["contact_force"] else 0
                        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = flag
                        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = flag
                    if "transparent" in msg:
                        opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1 if msg["transparent"] else 0
                    if "wireframe" in msg:
                        opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = 1 if msg["wireframe"] else 0
                    needs_render = True

            if playing or step_once:
                ts = time.perf_counter()
                for _ in range(substeps if playing else 1):
                    mujoco.mj_step(model, data)
                emit_native_frame((time.perf_counter() - ts) * 1000.0)
                needs_render = False
            elif needs_render:
                emit_native_frame(0.0)
                needs_render = False

            sleep_s = frame_dt - (time.perf_counter() - t0)
            if sleep_s > 0.002:
                time.sleep(sleep_s)
    finally:
        renderer.close()


def run_viewer(xml_path: Path) -> None:
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.viewer.launch(model, data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("verify", "stream", "native_stream", "viewer"), required=True)
    parser.add_argument("--xml", required=True)
    parser.add_argument("--out-png", default=None)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=320)
    args = parser.parse_args()

    xml_path = Path(args.xml)
    if args.mode == "verify":
        run_verify(xml_path, Path(args.out_png) if args.out_png else None)
    elif args.mode == "stream":
        run_stream(xml_path)
    elif args.mode == "native_stream":
        run_native_stream(xml_path, width=args.width, height=args.height)
    elif args.mode == "viewer":
        run_viewer(xml_path)


if __name__ == "__main__":
    main()
