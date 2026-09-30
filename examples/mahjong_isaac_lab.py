"""Load the mahjong asset in an existing Isaac Lab 2.x installation."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--steps", type=int, default=600)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
app = launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg


def main():
    """Drop a single tile onto a ground plane for visual and contact inspection."""
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120))
    sim.set_camera_view(eye=[0.09, -0.12, 0.10], target=[0.0, 0.0, 0.01])
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/Ground", ground)
    light = sim_utils.DomeLightCfg(intensity=2000.0)
    light.func("/World/Light", light)
    asset = Path(__file__).resolve().parents[1] / "assets/mahjong/red_zhong.usdc"
    tile = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Mahjong",
            spawn=sim_utils.UsdFileCfg(usd_path=str(asset)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.03)),
        )
    )
    sim.reset()
    for _ in range(args.steps):
        if not app.is_running():
            break
        tile.write_data_to_sim()
        sim.step()
        tile.update(sim.get_physics_dt())
    print("Final tile position (m):", tile.data.root_pos_w.tolist())


try:
    main()
finally:
    app.close()
