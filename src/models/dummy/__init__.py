"""A LeRobot policy that ignores its observations, `--policy.type=dummy`.

It checks an environment and the evaluation pipeline without a checkpoint, as
Isaac Lab's zero_agent.py and random_agent.py do for its tasks:

- `--policy.mode=constant` sends `--policy.value` every step, zeros by default;
- `--policy.mode=random` sends actions drawn uniformly from
  `[--policy.low, --policy.high]`, `[-1, 1]` by default.

value, low and high are lists, of one number for every action dimension or of
as many as the action has. They are in the policy's units, before the
environment's processors: degrees and the gripper on 0 to 100 for mahjong.
Load it with --policy.discover_packages_path, e.g. on mahjong, with the server
of env.lightbox.lerobot_plugin listening with --num_envs 2:

    PYTHONPATH=src uv run lerobot-eval \
        --policy.discover_packages_path=models.dummy --policy.type=dummy \
        --policy.mode=random --policy.low=[-5] --policy.high=[5] \
        --env.discover_packages_path=env.lightbox.lerobot_plugin --env.type=mahjong \
        --eval.batch_size=2 --eval.n_episodes=2
"""
