"""Official MuJoCo 4.2.0 Studio Web Viewer launcher (runs in Windows or WSL2 mujoco_env)."""
from __future__ import annotations

import argparse
from pathlib import Path

from mujoco.studio import app as studio_app
from mujoco.studio import launch_web
from mujoco.studio import viewer_protocol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", required=True)
    parser.add_argument("--port", type=int, default=8811)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()

    xml_path = Path(args.xml).resolve()
    cfg = viewer_protocol.ViewerConfig(
        title=f"MuJoCo Studio · {xml_path.parent.name}",
        width=960,
        height=640,
        gfx="web",
        http_port=args.port,
        private=not args.public,
        open_browser=False,
        hot_reload="model",
    )
    # Include official App UI + SIM_PLUGINS (StepControl + SimHistory) for real gravity, stepping & controls!
    launch_web.run(
        config=cfg,
        model_path=str(xml_path),
        plugins=[studio_app.App(), *studio_app.SIM_PLUGINS],
    )


if __name__ == "__main__":
    main()
