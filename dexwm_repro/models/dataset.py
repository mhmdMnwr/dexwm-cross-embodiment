"""HDF5 trajectory dataset for multi-embodiment particle world-model training."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class ParticleRolloutDataset(Dataset):
    """Slices multi-step rollout windows (X_t^(o), X_t^(e))_{t=0..K} from HDF5 trajectories."""

    def __init__(
        self,
        hdf5_paths: List[Tuple[str, str]],
        rollout_steps: int = 5,
        split: str = "train",
        val_split: float = 0.15,
        seed: int = 42,
    ):
        """Args:
        hdf5_paths: List of (embodiment_name, path_to_hdf5).
        rollout_steps: Number of prediction steps K per window.
        split: 'train' or 'val'.
        val_split: Fraction of trajectories held out per embodiment for validation.
        seed: Random seed for reproducible train/val trajectory splitting.
        """
        super().__init__()
        assert split in ("train", "val")
        self.rollout_steps = rollout_steps
        self.samples: List[Tuple[np.ndarray, np.ndarray, str]] = []
        self.embodiment_counts: Dict[str, int] = {}

        rng = np.random.default_rng(seed)
        for emb_name, h5_path in hdf5_paths:
            path = Path(h5_path)
            if not path.exists():
                raise FileNotFoundError(f"Dataset file not found: {path}")
            with h5py.File(path, "r") as f:
                traj_keys = sorted(k for k in f.keys() if k.startswith("traj_"))
                if len(traj_keys) == 0:
                    raise ValueError(f"No trajectories found in {path}")

                perm = rng.permutation(len(traj_keys))
                n_val = max(1, int(round(len(traj_keys) * val_split))) if len(traj_keys) > 1 else 0
                if split == "val":
                    chosen_idx = perm[:n_val]
                else:
                    chosen_idx = perm[n_val:] if n_val > 0 else perm

                window_count = 0
                for idx in chosen_idx:
                    grp = f[traj_keys[int(idx)]]
                    obj_p = grp["obj_particles"][:].astype(np.float32)  # [T, N_o, 3]
                    hand_p = grp["hand_particles"][:].astype(np.float32)  # [T, N_e, 3]
                    t_len = obj_p.shape[0]
                    if t_len <= rollout_steps:
                        continue
                    for t0 in range(t_len - rollout_steps):
                        t1 = t0 + rollout_steps + 1
                        self.samples.append((obj_p[t0:t1], hand_p[t0:t1], emb_name))
                        window_count += 1
                self.embodiment_counts[emb_name] = window_count

        if len(self.samples) == 0:
            raise ValueError(f"Zero valid rollout windows for split={split}, rollout_steps={rollout_steps}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        obj_seq, hand_seq, emb_name = self.samples[idx]
        return {
            "obj_seq": torch.from_numpy(obj_seq),    # [K+1, N_o, 3]
            "hand_seq": torch.from_numpy(hand_seq),  # [K+1, N_e, 3]
            "embodiment": emb_name,
        }
