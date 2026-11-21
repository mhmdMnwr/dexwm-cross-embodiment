# DexWM Reproduction: Cross-Embodiment Particle World Model

A small-scale reproduction and interactive 3D showcase of [*Scaling Cross-Embodiment World Models for Dexterous Manipulation*](https://arxiv.org/abs/2511.01177) (arXiv:2511.01177).

One **DPI-Net** particle world model—trained on random box pushes from an **Ability Hand (6 DoF)** and an **XHand (12 DoF)** in SAPIEN 3 physics—predicts object dynamics from a shared 50-point hand representation, plans closed-loop pushes with sampling-based MPC, and transfers zero-shot to an unseen **Allegro Hand**.

![Ability Hand and XHand in the interactive 3D showcase](docs/screenshots/01-hero-hands.png)

---

## Interactive 3D Showcase (`dexwm-site/`)

Built with Next.js 16, React Three Fiber, and Three.js, the presentation site turns the real simulator trajectories, validation loss curve, and MPC candidate rollouts into two interactive pages:

### Scroll Story (`/`)

| Surface-to-Point-Cloud Representation | Contact Graph & Live Training |
| :---: | :---: |
| ![Hands dissolving into 50 canonical surface points](docs/screenshots/02-point-cloud-dissolve.png) | ![DPI-Net contact graph and 3D validation loss curve](docs/screenshots/03-graph-training.png) |
| *Each hand dissolves into the 50 canonical surface points seen by the model.* | *4 cm radius contact graph, message passing, and real validation loss.* |

| Sampling-Based MPC Planning | Zero-Shot Transfer (Unseen Allegro Hand) |
| :---: | :---: |
| ![Ability Hand MPC planning with 40 imagined candidate futures](docs/screenshots/04-mpc-planning.png) | ![Zero-shot MPC planning with the unseen Allegro Hand](docs/screenshots/05-unseen-allegro-mpc.png) |
| *40 imagined future box poses (amber fan), chosen best plan, and goal outline.* | *Same world model driving the Allegro Hand, never seen during training.* |

![Ability Hand, Allegro Hand, and XHand closing showcase](docs/screenshots/06-three-hands-finale.png)

### Interactive Report (`/report`)

![Report overview with Allegro Hand and Shadow Hand](docs/screenshots/07-report-overview.png)

| Training Curve & Dual-Hand Rollouts | Closed-Loop MPC Results |
| :---: | :---: |
| ![Training section with validation MSE log curve](docs/screenshots/08-report-training.png) | ![Planning section with quantitative goal-distance reduction](docs/screenshots/09-report-planning.png) |
| *Log-scale validation MSE curve vs. still-box baseline alongside recorded pushes.* | *Closed-loop MPC goal distance (Chamfer + EMD) across both hands.* |

---

## Results Summary

Model trained on Colab T4 for 80 epochs (`cotrain_both`, epoch 54 checkpoint selected):

| Metric | Ability Hand (6 DoF) | XHand (12 DoF) |
|---|---|---|
| Validation MSE vs. *"box never moves"* baseline | **15× lower** | **60× lower** |
| Closed-loop MPC distance to goal (CD + EMD, 8 cycles) | **0.179 → 0.048 m** (-73%) | **0.179 → 0.039 m** (-78%) |

---

## Repository Structure

```text
.
├── dexwm_repro/            # SAPIEN 3 simulation, DPI-Net world model, training & MPC evaluation
├── dexwm-site/             # Interactive Next.js + Three.js 3D scroll story (/) and report (/report)
├── docs/screenshots/       # Captured screenshots of the interactive 3D web app
└── scale_embodiment_research_paper.pdf
```

---

## Quick Start

### 1. Run the Interactive 3D Site (`dexwm-site/`)

```bash
cd dexwm-site
npm install
npm run build && npm start   # http://localhost:3000 (scroll story) & /report
```

> Use `npm run dev` for development, or the production build above for smooth 3D playback.

### 2. Run the Research Pipeline (`dexwm_repro/`)

| Step | Command (run inside `dexwm_repro/`) |
|---|---|
| Tests | `python -m pytest -q tests` |
| Collect data (~25 s per 100 traj/hand) | `python data_collection/collect_push_box.py --num-trajs 100 --steps 25` |
| Train (GPU recommended) | `python train.py --mode cotrain_both --epochs 80` (also `ability_only`, `xhand_only`) |
| Closed-loop MPC evaluation | `python eval_mpc.py --checkpoint checkpoints/push_box/dpi_net_cotrain_both_best.pt --policy mpc random noop --trials 5` |
| Summarize table + chart | `python summarize_results.py --dir outputs/mpc` |

Easiest GPU training path: upload `dexwm_repro/notebooks/dexwm_colab.ipynb` to Google Colab (T4 runtime) and Run All. See [dexwm_repro/README.md](dexwm_repro/README.md) and [dexwm-site/README.md](dexwm-site/README.md) for full details.

---

## Evaluation Notes

* **Training:** validation MSE is reported alongside the trivial *"box never moves"* baseline.
* **Closed loop (real physics):** final CD + EMD to the goal for `mpc` (world model ranks candidates) vs. `random` (same action space, no model) vs. `noop`.
* **Zero-shot transfer:** single-hand models (`ability_only` / `xhand_only`) and the unseen **Allegro Hand** are evaluated without retraining.
* **Hyper-parameters:** paper settings are used for MPC (500 samples, H=4, 10 iterations, execute 2 steps); defaults not specified in the paper follow RoboPack conventions and are annotated in `dexwm_repro/configs/push_box.yaml`.
