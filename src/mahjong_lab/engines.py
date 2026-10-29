"""The physics engines and renderers the tasks run on, by name. No Isaac
Lab import, for what reads the command lines without it: record_args, the
launchers' Hub repos (hub_repos)."""

RENDERER = {
    "newton_mjwarp": "newton_renderer",
    "isaacsim_physx": "isaacsim_rtx",
    "ovphysx": "ovrtx",
}
"""The cameras' renderer per engine. Under PhysX, Newton's renderer left
gripper_cam where it started: the links' poses only reach a camera prim
riding them through Kit's own cameras. OvPhysX cannot share a process with
Kit, so its cameras take OVRTX, the RTX renderer without Kit."""
PHYSICS = tuple(RENDERER)
MIRABILIS_QUALITIES = ("newton", "high", "mac")
"""mirabilis' color tiers: newton draws the frames Newton's renderer does;
high and mac add soft shadows, the dome light and the USD materials."""
