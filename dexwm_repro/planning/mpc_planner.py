"""Sampling-based Model-Predictive Control (MPC) in particle space (Section III-D & IV-A).

Paper parameters:
- 500 candidate action sequences per iteration
- Planning horizon H = 4 steps
- 10 optimization iterations
- Execute first 2 steps before replanning
- Cost: J(X, G) = L_CD(X, G) + L_EMD(X, G)
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch

from embodiments.hand_fk import HandFK
from models.dpi_net import DPINet
from models.losses import chamfer_distance, emd_distance
from planning.primitives import (
    build_push_qpos_batch,
    compute_box_approach_xy_batch,
    compute_fingertip_offset_xy,
    sample_finger_postures,
)


@dataclass
class MPCCandidateResult:
    q_act_traj: np.ndarray        # [H+1, 6 + dof]
    needs_reposition: bool
    best_cost: float
    pred_cd: float
    pred_emd: float
    pred_final_obj: np.ndarray    # [N_o, 3]


def _wrap_angle(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class SamplingMPCPlanner:
    def __init__(
        self,
        model: DPINet,
        hand_fk: HandFK,
        num_samples: int = 500,
        horizon: int = 4,
        num_iters: int = 10,
        cd_weight: float = 1.0,
        emd_weight: float = 1.0,
        elite_frac: float = 0.1,
        rollout_chunk_size: int = 500,
        clearance: float = 0.008,
        seed: int = 0,
        random_policy: bool = False,
    ):
        # random_policy=True is the ablation baseline: same action parameterisation and
        # safety logic, but the world model is NOT used to rank candidates.
        self.random_policy = bool(random_policy)
        if self.random_policy:
            num_iters = 1
        self.model = model
        self.model.eval()
        self.hand_fk = hand_fk
        self.device = next(model.parameters()).device
        self.hand_fk.to(self.device)

        self.num_samples = int(num_samples)
        self.horizon = int(horizon)
        self.num_iters = int(num_iters)
        self.cd_weight = float(cd_weight)
        self.emd_weight = float(emd_weight)
        self.elite_frac = float(elite_frac)
        self.rollout_chunk_size = int(rollout_chunk_size)
        self.clearance = float(clearance)
        self.rng = np.random.default_rng(seed)

    def _rollout_and_score(
        self,
        curr_obj_pts: torch.Tensor,
        q_trajs: torch.Tensor,
        goal_pts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map joint sequences -> FK hand particles -> DPI-Net rollout -> CD + EMD cost."""
        bsz = q_trajs.shape[0]
        h_plus_1 = q_trajs.shape[1]
        dof_total = q_trajs.shape[2]

        all_cd = []
        all_emd = []
        all_final_obj = []

        with torch.no_grad():
            for start in range(0, bsz, self.rollout_chunk_size):
                end = min(bsz, start + self.rollout_chunk_size)
                q_chunk = q_trajs[start:end].to(self.device)
                cb = end - start

                hand_seq = self.hand_fk.forward_actuated(
                    q_chunk.reshape(cb * h_plus_1, dof_total)
                ).view(cb, h_plus_1, self.hand_fk.num_particles, 3)

                init_obj = curr_obj_pts.unsqueeze(0).expand(cb, -1, -1)
                pred_seq = self.model.rollout(init_obj, hand_seq)  # [cb, H, N_o, 3]
                final_obj = pred_seq[:, -1]  # [cb, N_o, 3]

                tgt = goal_pts.unsqueeze(0).expand(cb, -1, -1)
                cd_vals = chamfer_distance(final_obj, tgt, reduce_mean=False)
                emd_vals = emd_distance(final_obj, tgt, reduce_mean=False)

                all_cd.append(cd_vals)
                all_emd.append(emd_vals)
                all_final_obj.append(final_obj)

        cd_t = torch.cat(all_cd, dim=0)
        emd_t = torch.cat(all_emd, dim=0)
        final_obj_t = torch.cat(all_final_obj, dim=0)
        total_cost = self.cd_weight * cd_t + self.emd_weight * emd_t
        return total_cost, cd_t, emd_t, final_obj_t

    def plan_cycle(
        self,
        curr_obj_pts_np: np.ndarray,
        curr_q_urdf_np: np.ndarray,
        goal_pts_np: np.ndarray,
        allow_reposition: bool = True,
    ) -> MPCCandidateResult:
        """Run 10 CEM optimization iterations over 500 candidate H=4 pushing sequences."""
        curr_obj_t = torch.tensor(curr_obj_pts_np, dtype=torch.float32, device=self.device)
        goal_t = torch.tensor(goal_pts_np, dtype=torch.float32, device=self.device)

        curr_q_act = self.hand_fk.urdf_to_actuated_qpos(
            torch.tensor(curr_q_urdf_np, dtype=torch.float32, device=self.device)
        )
        curr_finger_q = curr_q_act[6:].detach().cpu().numpy()
        curr_yaw = float(curr_q_act[5].item())
        with torch.no_grad():
            curr_tip_off, _ = compute_fingertip_offset_xy(
                self.hand_fk,
                torch.tensor([curr_yaw], dtype=torch.float32, device=self.device),
                curr_q_act[6:].unsqueeze(0),
                clearance=self.clearance,
            )
        curr_contact_xy = curr_q_act[:2].detach().cpu().numpy() + curr_tip_off[0].cpu().numpy()

        # Bias initial search direction toward (goal_center - obj_center)
        obj_center = curr_obj_pts_np[:, :2].mean(axis=0)
        goal_center = goal_pts_np[:, :2].mean(axis=0)
        delta_center = goal_center - obj_center
        heuristic_theta = float(np.arctan2(delta_center[1], delta_center[0]))

        # Latent parameter vector:
        # [theta, lat_offset, yaw_rel, step_speed, noise_0x, noise_0y, ..., noise_{H-1}x, noise_{H-1}y]
        param_dim = 4 + 2 * self.horizon
        mean = np.zeros(param_dim, dtype=np.float32)
        mean[0] = heuristic_theta
        mean[3] = 0.018

        std = np.zeros(param_dim, dtype=np.float32)
        std[0] = np.pi * 0.75  # Explore full circle of push sides initially
        std[1] = 0.035
        std[2] = 0.35
        std[3] = 0.007
        std[4:] = 0.004

        # Pre-sample a pool of valid contact postures (3-5 fingers extended works well for box pushing)
        finger_pool = sample_finger_postures(
            self.hand_fk.hand_name, self.num_samples, self.rng, min_fingers=2, max_fingers=5
        )
        # Keep slot 0 as current finger posture for smooth continuation candidates
        finger_pool[0] = curr_finger_q

        best_res: Optional[MPCCandidateResult] = None
        n_elites = max(10, int(round(self.num_samples * self.elite_frac)))

        for it in range(self.num_iters):
            params = self.rng.normal(mean[None, :], std[None, :], size=(self.num_samples, param_dim)).astype(np.float32)
            # In iteration 0, ensure uniform coverage around the box + goal-directed samples
            if it == 0:
                n_uniform = self.num_samples // 2
                params[:n_uniform, 0] = self.rng.uniform(-np.pi, np.pi, size=n_uniform)
                params[:n_uniform, 1] = self.rng.uniform(-0.045, 0.045, size=n_uniform)

            params[:, 0] = _wrap_angle(params[:, 0])
            params[:, 1] = np.clip(params[:, 1], -0.055, 0.055)
            params[:, 2] = np.clip(params[:, 2], -0.6, 0.6)
            params[:, 3] = np.clip(params[:, 3], 0.003, 0.028)
            params[:, 4:] = np.clip(params[:, 4:], -0.008, 0.008)

            # Construct batch of q trajectories
            contact_starts = np.zeros((self.num_samples, 2), dtype=np.float32)
            yaws = _wrap_angle(params[:, 0] + params[:, 2])
            needs_repo = np.ones(self.num_samples, dtype=bool)
            step_deltas = np.zeros((self.num_samples, self.horizon, 2), dtype=np.float32)

            if it == 0:
                chosen_f_idx = np.arange(self.num_samples)
            else:
                # Re-sample from elite finger configurations
                chosen_f_idx = self.rng.choice(elite_f_idx, size=self.num_samples, replace=True)
            chosen_fingers = finger_pool[chosen_f_idx]

            # Vectorized straight-line + Gaussian noise step deltas
            u_vecs = np.stack([np.cos(params[:, 0]), np.sin(params[:, 0])], axis=-1)  # [B, 2]
            base_steps = u_vecs[:, None, :] * params[:, 3:4, None]
            noise_steps = params[:, 4:].reshape(self.num_samples, self.horizon, 2)
            step_deltas = base_steps + noise_steps

            # Reserve 20% of candidates as no-reposition local continuations if hand is near box
            dist_hand_to_box = float(np.linalg.norm(curr_contact_xy - obj_center))
            n_local = (self.num_samples // 5) if (dist_hand_to_box < 0.14 or not allow_reposition) else 0

            # Local continuations keep the current pose; all other candidates get a batched approach pose
            far = np.arange(self.num_samples) >= n_local
            contact_starts[:n_local] = curr_contact_xy
            yaws[:n_local] = curr_yaw
            chosen_fingers[:n_local] = curr_finger_q
            needs_repo[:n_local] = False
            if far.any():
                contact_starts[far] = compute_box_approach_xy_batch(
                    curr_obj_pts_np[:, :2],
                    self.hand_fk,
                    thetas=params[far, 0],
                    yaws=yaws[far],
                    finger_q=chosen_fingers[far],
                    lat_offsets=params[far, 1],
                    gap=0.012,
                )
                # Candidates that already start (almost) where the hand is need no repositioning
                near = far.copy()
                near[far] = (
                    np.linalg.norm(contact_starts[far] - curr_contact_xy, axis=1) < 0.025
                ) & (np.abs(_wrap_angle(yaws[far] - curr_yaw)) < 0.35)
                contact_starts[near] = curr_contact_xy
                yaws[near] = curr_yaw
                chosen_fingers[near] = curr_finger_q
                needs_repo[near] = False

            q_trajs = build_push_qpos_batch(
                hand_fk=self.hand_fk,
                contact_start_xy=torch.tensor(contact_starts, dtype=torch.float32, device=self.device),
                yaw=torch.tensor(yaws, dtype=torch.float32, device=self.device),
                finger_q=torch.tensor(chosen_fingers, dtype=torch.float32, device=self.device),
                step_deltas_xy=torch.tensor(step_deltas, dtype=torch.float32, device=self.device),
                clearance=self.clearance,
            )

            if self.random_policy:
                costs = torch.tensor(self.rng.random(self.num_samples), dtype=torch.float32)
                cds = emds = torch.full((self.num_samples,), float("nan"))
                final_objs = torch.zeros((self.num_samples, curr_obj_t.shape[0], 3))
            else:
                costs, cds, emds, final_objs = self._rollout_and_score(curr_obj_t, q_trajs, goal_t)
            costs_np = costs.detach().cpu().numpy()

            best_idx = int(np.argmin(costs_np))
            if best_res is None or costs_np[best_idx] < best_res.best_cost:
                best_res = MPCCandidateResult(
                    q_act_traj=q_trajs[best_idx].detach().cpu().numpy(),
                    needs_reposition=bool(needs_repo[best_idx]),
                    best_cost=float(costs_np[best_idx]),
                    pred_cd=float(cds[best_idx].item()),
                    pred_emd=float(emds[best_idx].item()),
                    pred_final_obj=final_objs[best_idx].detach().cpu().numpy(),
                )

            elite_order = np.argsort(costs_np)[:n_elites]
            elite_params = params[elite_order]
            elite_f_idx = chosen_f_idx[elite_order]

            # Circular mean for angle theta (param 0)
            sin_m = float(np.sin(elite_params[:, 0]).mean())
            cos_m = float(np.cos(elite_params[:, 0]).mean())
            mean[0] = float(np.arctan2(sin_m, cos_m))
            mean[1:] = elite_params[:, 1:].mean(axis=0)

            ang_diff = _wrap_angle(elite_params[:, 0] - mean[0])
            std[0] = max(0.08, float(np.std(ang_diff)))
            std[1:] = np.maximum(
                np.array([0.005, 0.05, 0.0015] + [0.001] * (2 * self.horizon), dtype=np.float32),
                elite_params[:, 1:].std(axis=0),
            )

        assert best_res is not None
        return best_res
