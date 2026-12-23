"""WSL2 MuJoCo + mujoco-warp 4.2.0 Multi-Body GPU Worker."""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp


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
    addrs = []
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            addrs.append((int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])))
    return addrs


def _randomize_worlds(mjm: mujoco.MjModel, d: mjw.Data, nworld: int, free_addrs: list[tuple[int, int]], seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    base_qpos = mjm.qpos0.copy()
    qpos = np.tile(base_qpos, (nworld, 1))
    qvel = np.zeros_like(d.qvel.numpy())

    for w in range(1, nworld):
        for qadr, _ in free_addrs:
            qpos[w, qadr + 0] += rng.uniform(-0.015, 0.015)
            qpos[w, qadr + 1] += rng.uniform(-0.015, 0.015)
            qpos[w, qadr + 2] += rng.uniform(0.0, 0.12)
            angle = rng.uniform(0.0, math.pi * 0.75)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis) + 1e-8
            qpos[w, qadr + 3 : qadr + 7] = [math.cos(angle * 0.5), *(axis * math.sin(angle * 0.5))]

    wp.copy(d.qpos, wp.array(qpos, dtype=d.qpos.dtype, device=d.qpos.device))
    wp.copy(d.qvel, wp.array(qvel, dtype=d.qvel.dtype, device=d.qvel.device))


def run_verify(xml_path: Path, nworld: int) -> None:
    wp.init()
    dev = str(wp.get_device())

    t0 = time.perf_counter()
    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=nworld)
    bodies = _discover_bodies(mjm)
    free_addrs = _free_joint_addrs(mjm)

    _randomize_worlds(mjm, d, nworld, free_addrs, seed=7)
    mjw.forward(m, d)
    mjw.step(m, d)
    wp.synchronize()
    compile_ms = (time.perf_counter() - t0) * 1000.0

    n_steps = 250
    t1 = time.perf_counter()
    for _ in range(n_steps):
        mjw.step(m, d)
    wp.synchronize()
    sim_ms = (time.perf_counter() - t1) * 1000.0

    qpos = d.qpos.numpy()
    xpos = d.xpos.numpy()
    nan_worlds = int(np.sum(~np.all(np.isfinite(qpos), axis=1)))
    first_bid = bodies[0][1] if bodies else 1
    z_vals = xpos[:, first_bid, 2]
    valid_z = z_vals[np.isfinite(z_vals)]
    nacon = int(d.nacon.numpy()[0]) if hasattr(d, "nacon") else 0

    result = {
        "ok": nan_worlds == 0,
        "engine": f"WSL2 mujoco-warp {mujoco.__version__}",
        "device": dev,
        "body_count": len(bodies),
        "nworld": nworld,
        "compile_ms": round(compile_ms, 2),
        "sim_steps": n_steps,
        "sim_wall_ms": round(sim_ms, 2),
        "effective_steps_per_sec": round((n_steps * nworld) / max(sim_ms / 1000.0, 1e-6), 1),
        "nan_worlds": nan_worlds,
        "active_contacts_total": nacon,
        "z_min": round(float(valid_z.min()), 4) if len(valid_z) else None,
        "z_max": round(float(valid_z.max()), 4) if len(valid_z) else None,
        "z_mean": round(float(valid_z.mean()), 4) if len(valid_z) else None,
    }
    _emit({"type": "verify_result", "result": result})


def run_stream(xml_path: Path, nworld: int) -> None:
    wp.init()
    dev = str(wp.get_device())

    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=nworld)
    bodies = _discover_bodies(mjm)
    free_addrs = _free_joint_addrs(mjm)

    _randomize_worlds(mjm, d, nworld, free_addrs, seed=101)
    mjw.forward(m, d)
    wp.synchronize()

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
    target_fps = 30.0
    frame_dt = 1.0 / target_fps
    substeps = max(1, int(round(frame_dt / max(mjm.opt.timestep, 1e-4))))
    sim_time = 0.0
    seed_counter = 102
    rng = np.random.default_rng()

    body_names = [name for name, _ in bodies]
    body_ids = [bid for _, bid in bodies]

    _emit({
        "type": "ready",
        "engine": f"WSL2 Warp {mujoco.__version__} ({dev})",
        "nworld": nworld,
        "bodies": body_names,
        "timestep": float(mjm.opt.timestep),
    })

    def send_frame(step_ms: float) -> None:
        xpos_all = d.xpos.numpy()
        xquat_all = d.xquat.numpy()
        qpos = d.qpos.numpy()
        nan_count = int(np.sum(~np.all(np.isfinite(qpos), axis=1)))
        nacon = int(d.nacon.numpy()[0]) if hasattr(d, "nacon") else 0

        poses = []
        for w in range(nworld):
            wb = []
            for bid in body_ids:
                p = xpos_all[w, bid]
                q = xquat_all[w, bid]
                if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
                    wb.append([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
                else:
                    wb.append([
                        round(float(p[0]), 4),
                        round(float(p[1]), 4),
                        round(float(p[2]), 4),
                        round(float(q[0]), 4),
                        round(float(q[1]), 4),
                        round(float(q[2]), 4),
                        round(float(q[3]), 4),
                    ])
            poses.append(wb)

        _emit({
            "type": "frame",
            "nworld": nworld,
            "bodies": body_names,
            "sim_time": round(sim_time, 4),
            "poses": poses,  # shape: [nworld][nbody][7]
            "contacts": nacon,
            "nan_count": nan_count,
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
                sim_time = 0.0
                seed_counter += 1
                _randomize_worlds(mjm, d, nworld, free_addrs, seed=seed_counter)
                mjw.forward(m, d)
                wp.synchronize()
                send_frame(0.0)
            elif cmd == "impulse":
                qvel = d.qvel.numpy().copy()
                for _, dadr in free_addrs:
                    qvel[:, dadr + 0] += rng.uniform(-0.8, 0.8, size=nworld)
                    qvel[:, dadr + 1] += rng.uniform(-0.8, 0.8, size=nworld)
                    qvel[:, dadr + 2] += rng.uniform(0.7, 1.5, size=nworld)
                    qvel[:, dadr + 3 : dadr + 6] += rng.uniform(-3.5, 3.5, size=(nworld, 3))
                wp.copy(d.qvel, wp.array(qvel, dtype=d.qvel.dtype, device=d.qvel.device))

        if playing or step_once:
            t_sim = time.perf_counter()
            steps_now = substeps if playing else 1
            for _ in range(steps_now):
                mjw.step(m, d)
            wp.synchronize()
            sim_time += steps_now * float(mjm.opt.timestep)
            step_ms = (time.perf_counter() - t_sim) * 1000.0
            send_frame(step_ms)

        elapsed = time.perf_counter() - loop_t0
        sleep_s = frame_dt - elapsed
        if sleep_s > 0.001:
            time.sleep(sleep_s)


def run_viewer(xml_path: Path) -> None:
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.viewer.launch(model, data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("verify", "stream", "viewer"), required=True)
    parser.add_argument("--xml", required=True)
    parser.add_argument("--nworld", type=int, default=16)
    args = parser.parse_args()

    xml_path = Path(args.xml)
    if args.mode == "verify":
        run_verify(xml_path, args.nworld)
    elif args.mode == "stream":
        run_stream(xml_path, args.nworld)
    elif args.mode == "viewer":
        run_viewer(xml_path)


if __name__ == "__main__":
    main()
