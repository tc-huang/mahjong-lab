"""What every mahjong task gives the SO-101: its actions, absolute joint
position targets for its six joints, unscaled and with no default offset;
and a config class per registered variant."""

from isaaclab.envs import mdp
from isaaclab.utils import configclass

from env.mahjong.assets import SO101_JOINTS


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(SO101_JOINTS),
        scale=1.0,
        use_default_offset=False,
        preserve_order=True,
    )


def with_tiles[Cfg](
    base: type[Cfg], name: str, n: int, face_set: str | None
) -> type[Cfg]:
    """base with n tiles and face_set, named name and kept in base's
    module, where the task's registration looks it up."""

    # Named apart from the fields: a class body reads a name it assigns
    # from the module, not from this function.
    @configclass
    class Variant(base):  # type: ignore[valid-type,misc]
        num_tiles: int = n
        faces: str | None = face_set

    Variant.__name__ = Variant.__qualname__ = name
    Variant.__module__ = base.__module__
    return Variant
