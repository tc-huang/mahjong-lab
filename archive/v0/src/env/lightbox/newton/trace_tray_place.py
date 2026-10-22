"""Trace one TrayRect episode of the Newton pick-and-place on MuJoCo C or MuJoCo-Warp.

Writes a CSV of the tile's center height above where it sits seated in the
pocket, frame by frame, with the policy's phase. On MuJoCo-Warp the tile goes
through the tray's floor once it is let go; see
src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md. Plot it with
scripts/plot_tray_place.py.

Run in the isaaclab3-newton-cpu:c9f9e22 image with PYTHONPATH=src:

    python -m env.lightbox.newton.trace_tray_place {cpu|warp} OUT.csv [SEED]
"""

import csv
import sys

import newton
import numpy as np
import warp as wp

SECONDS = 9.0


def use_solver(name):
    """Make every SolverMuJoCo run on MuJoCo C ("cpu") or MuJoCo-Warp ("warp")."""
    init = newton.solvers.SolverMuJoCo.__init__

    def patched(self, model, *args, **kwargs):
        kwargs["use_mujoco_cpu"] = name == "cpu"
        init(self, model, *args, **kwargs)

    newton.solvers.SolverMuJoCo.__init__ = patched


def main():
    solver, out = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    assert solver in ("cpu", "warp"), solver
    use_solver(solver)
    wp.init()
    wp.set_device("cpu")
    from env.lightbox.newton import pick_place as pp
    from env.lightbox.newton.scene import FRAME_DT, SCENE, Sim, open_scene, rotation

    # The first episode of `pick_place --headless --seed SEED`.
    rng = np.random.default_rng(seed)
    stage = open_scene(None, SCENE)
    bounds = stage.GetPrimAtPath("/Scene/Tray").GetCustomDataByKey("tray_randomization")
    pp.with_tray_at(
        stage, rng.uniform(*bounds["x_range_m"]), rng.uniform(*bounds["y_range_m"])
    )
    run = pp.PickPlaceEpisode(stage, Sim(stage))
    run.reset(*run.sample_tile(rng))
    seat = run.tray[:3] + rotation(run.tray[3:]) @ (
        0.0,
        0.0,
        run.spec["seated_tile_center_z_m"],
    )
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "phase", "tile_above_seat_mm", "gripper_rad"])
        for step in range(round(SECONDS / FRAME_DT)):
            if run.policy.done:
                run.sim.step()
            else:
                run.step()
            tile = run.sim.pose(pp.TILE)
            writer.writerow(
                [
                    round(step * FRAME_DT, 4),
                    run.policy.phase,
                    round(1000 * (tile[2] - seat[2]), 3),
                    round(float(run.observe()["q"][5]), 4),
                ]
            )
    print(f"{solver}: seated={run.result()[0]}")


if __name__ == "__main__":
    main()
