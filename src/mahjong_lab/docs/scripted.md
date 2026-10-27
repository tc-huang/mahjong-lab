# Scripted policies and experts

English | [繁體中文](scripted_zh_hant.md) · [Mahjong simulation environment v1](../README.md)

The scripted policies produce the demonstrations. They read the env's
state, not images, and plan on the arm's own Newton and MuJoCo models, so
they plan alike whichever physics engine the scene runs. This page is the
map of `scripted/`: its layers, what each may import, the two ways a policy
plans, and how a tool drives a task through an expert. How each task's
episodes are planned is in that task's document:
[Reach](scripted_policy.md), [Tray](tray.md#tray-scripted-policy),
[Stand](stand.md#stand-scripted-policy) and
[Rack](rack.md#scripted-policy-design).

## Layers

| Layer      | Modules                                                                                                                   | Imports                                                           | Does                                                                                                    |
| ---------- | ------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Pure tools | `trajectory.py`, `planning.py`, `perturbation.py`                                                                         | numpy only; no simulator (`tests/test_mahjong_isolation.py`)      | minimum-jerk moves, move speeds and joint jumps, each episode's random stream, the pushes off a hover   |
| Arm tools  | `kinematics.py`, `grasp.py`, `feedforward.py`, `moves.py`                                                                 | the arm's Newton and MuJoCo models; no Isaac Lab or torch         | IK, where a grasp holds a tile, servo feedforward, the moves and detours the pick-and-place plans share |
| Policies   | `policy.py`, `reach_policy.py`, `tray_policy.py`, `takeover.py`, `stand_policy.py`, `rack_policy.py`, `regrasp.py`        | the tools above; no Isaac Lab, torch, expert, bridge or recording | plan each episode from numpy state in the arm's frame and give every control step's servo goals         |
| Experts    | `expert.py`, `bridge.py`, and a bridge per task: `reach_bridge.py`, `tray_bridge.py`, `stand_bridge.py`, `rack_bridge.py` | Isaac Lab, torch, the policies                                    | read the env into a policy's frame, give its goals to the env as actions, and say what to record        |

Four rules keep the layers apart:

- Policies and the tools import nothing of Isaac Lab, torch, the experts
  or `recording.py`, so they can be tested and read without a simulator
  running.
- A policy imports another task's policy only to extend it:
  `takeover.py` extends the tray policy, `rack_policy.py` the stand
  policy.
- The experts depend on the policies, never the reverse, and what a task
  records of a plan (its `plan_fields`) lives in its bridge.
- The tools in `tools/` drive a task through the `Expert` interface;
  `recording.py` imports nothing from `scripted/`.

Two modules work around a learned policy rather than on their own:
`dagger.py` says when the tray policy takes an episode over and writes
what it did, for `tools/dagger.py`'s simulated DAgger
([Tray DAgger](tray.md#tray-dagger-simulated)); `regrasp.py` grasps a tile
again when the policy's jaws closed on it turned, for `tools/serve.py
--regrasp`.

## Policies

`ScriptedPolicy` (`policy.py`) is what every policy holds: the arm's
kinematics and servo feedforward, the free moves' peak speed, and the free
and straight moves between poses. A policy plans an episode one of two
ways:

- **`PlannedPolicy[P]`** plans the whole episode as it begins, a timetable
  `P` (a `StepPlan`), and `select_action` steps along it. Made to perturb,
  it also pushes the arm off the plan's hovers: `pushed` gives the goals
  the servos are sent while `select_action` keeps the plan's, the step's
  label. The reach and tray policies plan this way; the tray policy plans
  its place again once the tile is in the hand (`tray_bridge.place`).
- **`SegmentedPolicy[S]`** plans an episode a segment at a time, each from
  the env's state `S` as the one before ends: where a tile landed after it
  was set down decides how it is grasped again, so the episode cannot be
  planned ahead. Its `episode` is a generator that yields each segment's
  moves and receives the next state; `select_action(observe)` asks for
  that state when a segment ends; `stop(env_index, why)` ends an episode
  that cannot go on, and records why. The stand and rack policies plan
  this way; `episode` is the one abstract method.

```
ScriptedPolicy
├── PlannedPolicy[P]
│   ├── ReachPolicy                 reach_policy.py
│   └── TrayPolicy                  tray_policy.py
│       └── TakeoverPolicy          takeover.py
└── SegmentedPolicy[S]
    └── StandPolicy                 stand_policy.py
        └── RackingPolicy           rack_policy.py
            ├── RackPolicy          the tile starts standing (Rack tasks)
            └── StandRackPolicy     the tile starts on the pad (StandRack tasks)
```

A policy's moves are named segments (`Moves.join`), and a duration
constant is named for the segment it times: `RELEASE_S` is how long the
`"release"` segment takes, `LET_GO_S` the `"let go"` one's. The same name
in `tray_policy.py`, `stand_policy.py` and `rack_policy.py` is the same
kind of segment, with each task's own length.

Points are in the arm's frame and joints in `SO101_JOINTS`' order. Each
episode draws from its own random stream, seeded by (seed, environment,
episode) (`planning.policy_rng`), so its plan does not depend on what the
other environments drew or when they reset.

## Experts

An expert binds a policy to an env. `Expert[P]` (`expert.py`) is the
interface every tool drives, `P` being what `reset` returns of a plan:

| Method                    | Returns                                                                                               |
| ------------------------- | ----------------------------------------------------------------------------------------------------- |
| `reset(env_ids)`          | plans the episodes that have just begun, from the env's state, and returns their plans by environment |
| `select_action()`         | the step's goals as the env's action: the demonstration's own, which label the step                   |
| `pushed(intended_action)` | what the servos are sent: `intended_action`, or the pushed goals while the policy perturbs            |
| `plan_fields(plans)`      | what the recorded episodes take of the plans `reset` returned, the HDF5's `plan/` fields              |

`PlannedExpert` and `SegmentedExpert` fill in `select_action` and `pushed`
for the two kinds of policy; a `SegmentedExpert` also reads the env's
state for each segment (`observe`) and pushes nothing. Each task's bridge
holds its expert and the reading of its state:

```
Expert[P]
├── PlannedExpert[P]
│   ├── ReachExpert                 reach_bridge.py
│   └── TrayExpert                  tray_bridge.py
└── SegmentedExpert[P, S]
    ├── StandExpert                 stand_bridge.py
    └── RackingExpert[P, R]         rack_bridge.py
        ├── RackExpert
        └── StandRackExpert
```

`rack_bridge.rack_expert(env, ...)` picks `RackExpert` or
`StandRackExpert` from the env's `start_standing`, and each refuses an env
of the other kind. `bridge.py` has what every bridge shares: the engine,
the arm's joint positions, goals as an action, and which episodes a step
ended.

## How a tool drives a task

`tools/record.py` and the acceptance runs (`run_scripted.py`,
`run_tray.py`, `run_stand.py`, `run_rack.py`) build an expert for the env
and step it the same way for every task:

```python
expert = scripted_expert(env, options)  # record.py; the runs build theirs
env.reset()
started = list(range(env.num_envs))
while ...:
    new_plans = expert.reset(started)  # plan the episodes that began
    intended = expert.select_action()  # the demonstration's goals
    taken = expert.pushed(intended)  # what the servos are sent
    _, _, terminated, truncated, _ = env.step(taken)
    started = episodes_ended(terminated, truncated)
```

`record.py`'s `record_step` is that step with the recorder's part:
`intended_actions` beside the actions taken, and `plan_fields(new_plans)`
for the episodes that began ([Recording](recording.md)). `tools/dagger.py`
is the exception: a learned policy acts until the takeover, so it drives
`TakeoverPolicy` through `tray_bridge`'s functions rather than an expert.

## Where to start reading

1. `trajectory.py`, `planning.py`, then `kinematics.py` (`top_down`,
   `tilted`, `solve_tilted`): how a pose is solved and a move timed.
2. `grasp.py`, `moves.py`, `perturbation.py`, `policy.py`: what the plans
   are built from.
3. `reach_policy.py` with `reach_bridge.py`, the shortest policy and
   expert, and `expert.py`.
4. `tray_policy.py` (`reset`, then `place`) with `tray_bridge.py`, then
   `takeover.py`.
5. `stand_policy.py`, its `episode` first and the helpers after, with
   `stand_bridge.py`; then `rack_policy.py` with `rack_bridge.py`.

`feedforward.py` and `regrasp.py` can be read on their own.
