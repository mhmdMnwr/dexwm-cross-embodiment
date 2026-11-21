"""ManiSkill / SAPIEN agent wrappers for Ability Hand (6-DoF) and XHand (12-DoF)."""

from copy import deepcopy
from typing import Dict, List

import numpy as np
import sapien
import torch

from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import PDJointPosControllerConfig, deepcopy_dict
from mani_skill.agents.registration import register_agent
from mani_skill.utils import sapien_utils

from embodiments.hand_fk import ASSET_URDF_DIR, HAND_SPECS, ROOT_JOINT_NAMES, HandSpecConfig


class FloatingTwoHandBase(BaseAgent):
    disable_self_collisions = True

    finger_joint_stiffness = 1e4
    finger_joint_damping = 1e3
    finger_joint_force_limit = 1e2
    float_joint_stiffness = 1e4
    float_joint_damping = 1e3
    float_joint_force_limit = 1e2

    SPEC: HandSpecConfig = None
    TIP_URDF_CONFIG: Dict = None

    def __init__(self, *args, **kwargs):
        assert self.SPEC is not None
        self.uid = self.SPEC.uid
        self.urdf_path = str(ASSET_URDF_DIR / self.SPEC.urdf_rel_path)
        self.urdf_config = self.TIP_URDF_CONFIG
        self.joint_names = list(self.SPEC.urdf_finger_joints)
        self.tip_link_names = list(self.SPEC.tip_link_names)
        self.palm_link_name = self.SPEC.palm_link_name

        super().__init__(*args, **kwargs)

        base_qpos = np.array(self.SPEC.base_qpos_default, dtype=np.float32)
        fingers_qpos = np.zeros(len(self.joint_names), dtype=np.float32)
        for idx, jname in enumerate(self.joint_names):
            if jname in self.SPEC.mimic_coupling:
                _, _, offset = self.SPEC.mimic_coupling[jname]
                fingers_qpos[idx] = offset
        fingers_down_qpos = np.concatenate([base_qpos, fingers_qpos])

        self.keyframes = dict(
            fingers_down=Keyframe(
                qpos=fingers_down_qpos,
                pose=sapien.Pose([0, 0, 0], q=[1, 0, 0, 0]),
            )
        )

    def _after_init(self):
        self.tip_links: List[sapien.Entity] = sapien_utils.get_objs_by_names(
            self.robot.get_links(), self.tip_link_names
        )
        self.palm_link: sapien.Entity = sapien_utils.get_obj_by_name(
            self.robot.get_links(), self.palm_link_name
        )

    @property
    def _controller_configs(self):
        float_pd_joint_pos = PDJointPosControllerConfig(
            joint_names=ROOT_JOINT_NAMES,
            lower=None,
            upper=None,
            stiffness=self.float_joint_stiffness,
            damping=self.float_joint_damping,
            force_limit=self.float_joint_force_limit,
            normalize_action=False,
        )
        joint_pos = PDJointPosControllerConfig(
            self.joint_names,
            None,
            None,
            self.finger_joint_stiffness,
            self.finger_joint_damping,
            self.finger_joint_force_limit,
            normalize_action=False,
        )
        joint_delta_pos = PDJointPosControllerConfig(
            self.joint_names,
            -0.1,
            0.1,
            self.finger_joint_stiffness,
            self.finger_joint_damping,
            self.finger_joint_force_limit,
            use_delta=True,
        )
        float_pd_joint_delta_pos = deepcopy(float_pd_joint_pos)
        float_pd_joint_delta_pos.use_delta = True
        float_pd_joint_delta_pos.normalize_action = True
        float_pd_joint_delta_pos.lower = -0.1
        float_pd_joint_delta_pos.upper = 0.1

        controller_configs = dict(
            pd_joint_pos=dict(
                root=float_pd_joint_pos,
                fingers=joint_pos,
            ),
            pd_joint_delta_pos=dict(
                root=float_pd_joint_delta_pos,
                fingers=joint_delta_pos,
            ),
        )
        return deepcopy_dict(controller_configs)


@register_agent()
class FloatingAbilityHandRight(FloatingTwoHandBase):
    SPEC = HAND_SPECS["ability_hand"]
    uid = SPEC.uid
    TIP_URDF_CONFIG = dict(
        _materials=dict(tip=dict(static_friction=2.0, dynamic_friction=1.0, restitution=0.0)),
        link={
            "thumb_tip": dict(material="tip", patch_radius=0.1, min_patch_radius=0.1),
            "index_tip": dict(material="tip", patch_radius=0.1, min_patch_radius=0.1),
            "middle_tip": dict(material="tip", patch_radius=0.1, min_patch_radius=0.1),
            "ring_tip": dict(material="tip", patch_radius=0.1, min_patch_radius=0.1),
        },
    )


@register_agent()
class FloatingAllegroRight(FloatingTwoHandBase):
    SPEC = HAND_SPECS["allegro"]
    uid = SPEC.uid
    TIP_URDF_CONFIG = dict(
        _materials=dict(tip=dict(static_friction=2.0, dynamic_friction=1.0, restitution=0.0)),
        link={n: dict(material="tip", patch_radius=0.1, min_patch_radius=0.1) for n in ("th_tip", "ff_tip", "mf_tip", "rf_tip")},
    )


@register_agent()
class FloatingXHandRight(FloatingTwoHandBase):
    SPEC = HAND_SPECS["xhand"]
    uid = SPEC.uid
    TIP_URDF_CONFIG = dict(
        _materials=dict(tip=dict(static_friction=2.0, dynamic_friction=1.0, restitution=0.0)),
        link={
            "right_hand_thumb_rota_tip": dict(material="tip", patch_radius=0.1, min_patch_radius=0.1),
            "right_hand_index_rota_tip": dict(material="tip", patch_radius=0.1, min_patch_radius=0.1),
            "right_hand_mid_tip": dict(material="tip", patch_radius=0.1, min_patch_radius=0.1),
            "right_hand_ring_tip": dict(material="tip", patch_radius=0.1, min_patch_radius=0.1),
            "right_hand_pinky_tip": dict(material="tip", patch_radius=0.1, min_patch_radius=0.1),
        },
    )
