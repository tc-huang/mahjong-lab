"""The mahjong tasks as a LeRobot plugin: `--env.discover_packages_path=
mahjong_lab.lerobot_plugin` makes LeRobot import this package and each module in it,
and mahjong_env registers `--env.type=mahjong` as it is imported. LeRobot
walks the package's modules, so the plugin has to be a package; see
mahjong_env for what it does.
"""
