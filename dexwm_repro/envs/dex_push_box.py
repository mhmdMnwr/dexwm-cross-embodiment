"""Real SAPIEN / ManiSkill environment for cross-embodiment rigid Object Pushing (DexPushBox-v1)."""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import sapien
import torch
import trimesh

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import SimConfig

# Import agents so @register_agent() runs
import embodiments.sap_agents  # noqa: F401
from embodiments.hand_fk import UID_TO_HAND, HandFK, farthest_point_sampling_np


def transform_points_np(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ H[:3, :3].T + H[:3, 3]


def sample_canonical_box_particles(half_size: Tuple[float, float, float], n_pts: int = 100) -> np.ndarray:
    """Deterministic FPS surface particles on a rigid box in its local frame."""
    extents = [2.0 * float(h) for h in half_size]
    box_mesh = trimesh.creation.box(extents=extents)
    np.random.seed(2025)
    dense_pts, _ = trimesh.sample.sample_surface(box_mesh, max(2000, n_pts * 20))
    fps_pts, _ = farthest_point_sampling_np(dense_pts.astype(np.float32), n_pts)
    return fps_pts.astype(np.float32)


@register_env("DexPushBox-v1", max_episode_steps=200)
class DexPushBoxEnv(BaseEnv):
    """Tabletop rigid-body box pushing & reorientation with Ability Hand (6-DoF) or XHand (12-DoF)."""

    SUPPORTED_ROBOTS = [
        "dexwm_ability_hand_right",
        "dexwm_xhand_right",
        "dexwm_allegro_right",
    ]

    def __init__(
        self,
        *args,
        robot_uids: str = "dexwm_ability_hand_right",
        box_half_size: Tuple[float, float, float] = (0.06, 0.04, 0.025),
        box_density: float = 150.0,
        box_static_friction: float = 0.4,
        box_dynamic_friction: float = 0.3,
        num_hand_particles: int = 50,
        num_object_particles: int = 100,
        control_freq: int = 20,
        sim_freq: int = 200,
        **kwargs,
    ):
        self.box_half_size = tuple(float(x) for x in box_half_size)
        self.box_density = float(box_density)
        self.box_static_friction = float(box_static_friction)
        self.box_dynamic_friction = float(box_dynamic_friction)
        self.num_hand_particles = int(num_hand_particles)
        self.num_object_particles = int(num_object_particles)
        self._control_freq = int(control_freq)
        self._sim_freq = int(sim_freq)

        self.hand_name = UID_TO_HAND[robot_uids]
        self.hand_fk = HandFK(self.hand_name, num_particles=self.num_hand_particles, device="cpu")
        self.canonical_box_pts = sample_canonical_box_particles(
            self.box_half_size, n_pts=self.num_object_particles
        )
        self.goal_pose_xy_yaw = np.array([0.08, 0.06, np.pi / 4.0], dtype=np.float32)

        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self) -> SimConfig:
        return SimConfig(
            control_freq=self._control_freq,
            sim_freq=self._sim_freq,
        )

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=[0.32, -0.32, 0.36], target=[0.0, 0.0, 0.03])
        return CameraConfig("render_camera", pose, 512, 512, 1.0, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[0.0, 0.0, 0.0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(env=self)
        self.table_scene.build()

        # Dynamic rigid box on table
        builder = self.scene.create_actor_builder()
        box_mat = sapien.pysapien.physx.PhysxMaterial(
            static_friction=self.box_static_friction,
            dynamic_friction=self.box_dynamic_friction,
            restitution=0.0,
        )
        builder.add_box_collision(
            half_size=list(self.box_half_size),
            material=box_mat,
            density=self.box_density,
        )
        builder.add_box_visual(
            half_size=list(self.box_half_size),
            material=sapien.render.RenderMaterial(base_color=[0.85, 0.25, 0.20, 1.0]),
        )
        builder.initial_pose = sapien.Pose(p=[0.0, 0.0, self.box_half_size[2]])
        self.box = builder.build(name="push_box")

        # Kinematic translucent target ghost box for visual evaluation
        goal_builder = self.scene.create_actor_builder()
        goal_builder.add_box_visual(
            half_size=list(self.box_half_size),
            material=sapien.render.RenderMaterial(base_color=[0.20, 0.75, 0.35, 0.35]),
        )
        goal_builder.initial_pose = sapien.Pose(p=[0.08, 0.06, self.box_half_size[2]])
        self.goal_box = goal_builder.build_kinematic(name="goal_box")

    def _initialize_episode(self, env_idx: torch.Tensor, options: Optional[dict] = None):
        options = options or {}
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            # Set initial box pose
            init_box = options.get("init_box_xy_yaw", [0.0, 0.0, 0.0])
            bx, by, byaw = float(init_box[0]), float(init_box[1]), float(init_box[2])
            bq = [float(np.cos(byaw / 2.0)), 0.0, 0.0, float(np.sin(byaw / 2.0))]
            self.box.set_pose(Pose.create_from_pq(p=[bx, by, self.box_half_size[2]], q=bq))

            # Set target box pose
            goal_box = options.get("goal_box_xy_yaw", [0.08, 0.06, float(np.pi / 4.0)])
            gx, gy, gyaw = float(goal_box[0]), float(goal_box[1]), float(goal_box[2])
            self.goal_pose_xy_yaw = np.array([gx, gy, gyaw], dtype=np.float32)
            gq = [float(np.cos(gyaw / 2.0)), 0.0, 0.0, float(np.sin(gyaw / 2.0))]
            self.goal_box.set_pose(Pose.create_from_pq(p=[gx, gy, self.box_half_size[2]], q=gq))

            # Reset hand to canonical fingers-down pose (or custom qpos)
            if "init_hand_qpos" in options:
                qpos = np.asarray(options["init_hand_qpos"], dtype=np.float32)
            else:
                qpos = self.agent.keyframes["fingers_down"].qpos.copy()
                # Place hand initially above/beside the box safely
                qpos[0] = bx - 0.14
                qpos[1] = by
                qpos[2] = 0.25
            self.agent.reset(torch.tensor(qpos, device=self.device).unsqueeze(0).repeat(b, 1))

        # Cache link lookup matching SAPIEN robot links for particle extraction
        self._link_map = {link.name: link for link in self.agent.robot.get_links()}
        self._active_joint_names = [j.name for j in self.agent.robot.get_active_joints()]
        self._sapien_to_urdf_idx = [
            self._active_joint_names.index(jn) for jn in self.hand_fk.all_urdf_joints
        ]

    def get_urdf_qpos_np(self) -> np.ndarray:
        """Return actual joint positions [D_urdf] in exact HandFK.all_urdf_joints order."""
        q_sapien = self.agent.robot.get_qpos()[0].detach().cpu().numpy()
        return q_sapien[self._sapien_to_urdf_idx].astype(np.float32)

    def get_sim_hand_particles_np(self) -> np.ndarray:
        """Transform canonical link-local particles using SAPIEN's live simulated link poses."""
        chunks = []
        for lname in self.hand_fk.particle_link_names:
            pts_local = self.hand_fk.local_points_by_link[lname].detach().cpu().numpy()
            H = self._link_map[lname].pose.to_transformation_matrix()[0].detach().cpu().numpy()
            chunks.append(transform_points_np(H, pts_local))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def get_sim_object_particles_np(self) -> np.ndarray:
        """Transform canonical box surface particles using SAPIEN's live box pose."""
        H = self.box.pose.to_transformation_matrix()[0].detach().cpu().numpy()
        return transform_points_np(H, self.canonical_box_pts).astype(np.float32)

    def get_goal_particles_np(self) -> np.ndarray:
        """Return target box surface particles G in world frame."""
        H = self.goal_box.pose.to_transformation_matrix()[0].detach().cpu().numpy()
        return transform_points_np(H, self.canonical_box_pts).astype(np.float32)

    def get_push_z(self, q_act_fingers: np.ndarray, clearance: float = 0.008) -> float:
        """Compute root_z so lowest fingertip/hand particle sits at `clearance` above table z=0."""
        q_act = np.zeros(len(self.hand_fk.actuated_joints), dtype=np.float32)
        q_act[:6] = np.array(self.hand_fk.spec.base_qpos_default, dtype=np.float32)
        q_act[2] = 0.0
        q_act[6:] = q_act_fingers
        with torch.no_grad():
            pts = self.hand_fk.forward_actuated(torch.from_numpy(q_act)).cpu().numpy()
        min_z = float(pts[:, 2].min())
        return float(-min_z + clearance)

    def step_actuated_qpos(self, q_act_target: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Command an actuated joint target vector [6 + dof] and step SAPIEN physics."""
        q_urdf_target = (
            self.hand_fk.actuated_to_urdf_qpos(torch.tensor(q_act_target, dtype=torch.float32))
            .cpu()
            .numpy()
        )
        # SAPIEN pd_joint_pos expects action ordered as [root_joints (6), finger_joints]
        # which equals HandFK.all_urdf_joints order!
        self.step(q_urdf_target)
        return (
            self.get_sim_hand_particles_np(),
            self.get_sim_object_particles_np(),
            self.get_urdf_qpos_np(),
        )

    def safe_reposition(
        self,
        q_act_target: np.ndarray,
        high_z: float = 0.24,
        n_lift: int = 4,
        n_move: int = 8,
        n_lower: int = 5,
    ) -> None:
        """Collision-free lift -> translate/posture -> lower repositioning (like RoboPack)."""
        curr_urdf = self.get_urdf_qpos_np()
        curr_act = self.hand_fk.urdf_to_actuated_qpos(torch.from_numpy(curr_urdf)).numpy()

        # 1. Lift straight up to high_z
        q_lift = curr_act.copy()
        q_lift[2] = high_z
        for alpha in np.linspace(0.0, 1.0, n_lift + 1)[1:]:
            self.step_actuated_qpos((1.0 - alpha) * curr_act + alpha * q_lift)

        # 2. Move laterally and set finger posture / wrist orientation at high_z
        q_above = q_act_target.copy()
        q_above[2] = high_z
        for alpha in np.linspace(0.0, 1.0, n_move + 1)[1:]:
            self.step_actuated_qpos((1.0 - alpha) * q_lift + alpha * q_above)

        # 3. Lower vertically to contact/push height
        for alpha in np.linspace(0.0, 1.0, n_lower + 1)[1:]:
            self.step_actuated_qpos((1.0 - alpha) * q_above + alpha * q_act_target)

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info)

    def _get_obs_extra(self, info: Dict):
        return dict(
            box_pose=self.box.pose.raw_pose,
            goal_pose=self.goal_box.pose.raw_pose,
        )

    def evaluate(self):
        return dict(success=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
