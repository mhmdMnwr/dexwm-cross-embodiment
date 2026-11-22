# DexWM: a small cross-embodiment world model

A small demo of the paper *Scaling Cross-Embodiment World Models for Dexterous Manipulation*
([arXiv:2511.01177](https://arxiv.org/abs/2511.01177)).

**Idea:** turn every robot hand into a cloud of points. Then a single neural network can learn how a box
moves when *any* hand pushes it, whether the hand has 6 joints or 12.

## How it works

```
 SAPIEN simulator          data (.h5)               DPI-Net (graph NN)            MPC planner
 random hand pushes  ──►  hand points  (50×3)  ──►  "if the hand moves like  ──►  tries 500 hand motions
 Ability Hand + XHand     box points   (100×3)       this, the box goes there"    in imagination, picks the
                          per step                                                best, runs it in physics
```

1. **Data:** `collect_push_box.py` makes a floating hand push a box randomly in SAPIEN physics
   (100 pushes × 25 steps per hand). At each step it saves 50 points on the hand and 100 points on the box.
2. **Model input:** box points, hand points, and how far each hand point moves this step (the action).
   Points closer than 4 cm are connected into a graph.
3. **Model output:** one rigid motion of the box (rotation + translation), which gives the box points at
   the next step.
4. **Training:** predict 5 steps ahead autoregressively, with MSE loss against the real box points. Both
   hands are mixed in the same model.
5. **Use:** the planner imagines candidate hand motions with the model, keeps those that bring the box
   closest to the goal, executes 2 steps, and replans.

## Results (model trained on Colab T4, 80 epochs)

| | Ability Hand | XHand |
|---|---|---|
| Prediction error vs the "box never moves" baseline | 15× lower | 60× lower |
| Distance to goal with MPC (real physics, 8 cycles) | 0.179 → 0.048 | 0.179 → 0.039 |

## File architecture

```
dexwm_repro/
├── configs/push_box.yaml        all settings (paper values are marked [PAPER])
├── assets/
│   ├── robot_hand_urdf/         URDF + meshes of the Ability Hand and the XHand
│   └── canonical/               fixed 50-point sampling of each hand's surface
├── embodiments/
│   ├── hand_fk.py               forward kinematics: joint angles → 3D hand points
│   └── sap_agents.py            registers the floating hands as SAPIEN robots
├── envs/dex_push_box.py         simulation environment: table, box, hand, goal (DexPushBox-v1)
├── data_collection/
│   └── collect_push_box.py      generates random pushes → data/push_box/{hand}_push_box.h5
├── models/
│   ├── dpi_net.py               the world model (graph neural network + rigid-motion head)
│   ├── graph_builder.py         connects nearby points (4 cm radius)
│   ├── dataset.py               loads the .h5 files into 5-step training windows
│   └── losses.py                MSE, Chamfer distance, EMD
├── planning/
│   ├── primitives.py            finger postures, approach pose, push trajectories
│   └── mpc_planner.py           sampling MPC that ranks hand motions with the model
├── train.py                     training loop → checkpoints/push_box/
├── eval_mpc.py                  closed-loop test: mpc vs random vs noop policies
├── summarize_results.py         results table + bar chart
├── model_demo.py                3D viewer: model moves the box, real physics shown as an outline
├── view_hands.py                3D viewer of training-style pushes (no model needed)
├── viz3d.py / viz.py            three.js HTML viewer / matplotlib GIF helpers
├── tests/                       model, kinematics, contact and planner tests
├── notebooks/dexwm_colab.ipynb  Colab notebook: install → test → collect → train → download
├── scripts/build_colab_notebook.py   rebuilds the notebook and ../dexwm_repro.zip
├── scripts/story/               builds the earlier single-file presentation (outputs/dexwm_story.html)
├── scripts/site/                data for ../dexwm-site: report (build_site_data.py), film (capture_plans.py, build_film_data.py)
├── scripts/blender/             Blender: bake the hand surface textures, Cycles showcase of the three hands, the outro film (outro.py)
├── checkpoints/push_box/        trained model (.pt), loss history, loss curve
├── data/push_box/               collected trajectories (.h5)
├── data/fresh_unseen/           8 extra pushes per hand (seed 777) used only to test the model
└── outputs/                     generated viewers, results and dexwm_story.html (the presentation)
```

## Commands (run inside `dexwm_repro/`)

| Step | Command |
|---|---|
| Tests | `python -m pytest -q tests` |
| Collect data | `python data_collection/collect_push_box.py --num-trajs 100 --steps 25` |
| Train (GPU) | `python train.py --mode cotrain_both --epochs 80` |
| 3D demo of the model | `python model_demo.py --checkpoint checkpoints/push_box/dpi_net_cotrain_both_best.pt` |
| Compare with baselines | `python eval_mpc.py --checkpoint checkpoints/push_box/dpi_net_cotrain_both_best.pt --policy mpc random noop --trials 5` |

**Training on Colab:** upload `notebooks/dexwm_colab.ipynb`, choose a T4 GPU runtime, click Run all, and upload
`../dexwm_repro.zip` when asked. It downloads `dexwm_model.zip`; unzip it into `checkpoints/push_box/`.

Open the `.html` files in `outputs/` in any browser to view them in 3D.
