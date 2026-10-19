"""The mahjong tasks, imported by Isaac Lab through the isaaclab.tasks entry
point; importing them registers every task with gymnasium."""

from env.mahjong.tasks.rack.config import so101 as rack_so101  # noqa: F401
from env.mahjong.tasks.reach.config import so101  # noqa: F401
from env.mahjong.tasks.stand.config import so101 as stand_so101  # noqa: F401
from env.mahjong.tasks.tray.config import so101 as tray_so101  # noqa: F401
