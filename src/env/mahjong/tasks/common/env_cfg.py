"""The Isaac Lab config every mahjong task shares: what the policy sees,
and no rewards."""

from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from env.mahjong.assets import SO101_JOINTS
from env.mahjong.tasks.common.mdp.observations import target_face


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=list(SO101_JOINTS), preserve_order=True
                )
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class ImagesCfg(ObsGroup):
        """RGB as the cameras give it, as LeRobot records it."""

        front_cam = ObsTerm(
            func=mdp.image_rgb,
            params={"sensor_cfg": SceneEntityCfg("front_cam"), "normalize": False},
        )
        gripper_cam = ObsTerm(
            func=mdp.image_rgb,
            params={"sensor_cfg": SceneEntityCfg("gripper_cam"), "normalize": False},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class TaskCfg(ObsGroup):
        target_face = ObsTerm(func=target_face)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    images: ImagesCfg = ImagesCfg()
    task: TaskCfg = TaskCfg()


@configclass
class RewardsCfg:
    """None: the tasks are for imitation learning."""
