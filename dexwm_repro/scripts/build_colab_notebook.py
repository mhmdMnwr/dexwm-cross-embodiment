"""Build dexwm_repro.zip (code + URDF assets) and notebooks/dexwm_colab.ipynb.

Run from anywhere:  python scripts/build_colab_notebook.py
"""

import zipfile
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = REPO_ROOT.parent / "dexwm_repro.zip"
EXCLUDE_TOP = {"notebooks", "outputs", "checkpoints", "data", ".venv"}


def _bundle_files():
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if "__pycache__" in rel.parts or ".pytest_cache" in rel.parts or rel.parts[0] in EXCLUDE_TOP:
            continue
        yield p, f"dexwm_repro/{rel.as_posix()}"


def build_zip() -> Path:
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(REPO_ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(REPO_ROOT)
            if "__pycache__" in rel.parts or ".pytest_cache" in rel.parts or rel.parts[0] in EXCLUDE_TOP:
                continue
            zf.write(p, f"dexwm_repro/{rel.as_posix()}")
    print(f"Wrote {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")
    return ZIP_PATH


MD = nbf.v4.new_markdown_cell
CODE = nbf.v4.new_code_cell

CELLS = [
    MD("""# DexWM: train the cross-embodiment world model on Colab

Trains one DPI-Net world model on **Ability Hand (6 DoF)** + **XHand (12 DoF)** box-pushing data from SAPIEN
(arXiv:2511.01177).

**Web Colab:** *Runtime* > *Change runtime type* > **T4 GPU**, then *Runtime* > **Run all**. Cell 1 shows an upload button:
select `dexwm_repro.zip` from your presentation folder. Keep the tab open while it trains.
Cell 1 stops if not running on Colab.

**Result:** `/content/dexwm_model.zip`, containing the checkpoint `dpi_net_cotrain_both_best.pt`, the training
history and the loss curve. The last cell downloads it automatically; otherwise use the Files panel (folder icon on the left)."""),

    CODE("""# 1. Check we are on Colab, then get the code: upload dexwm_repro.zip when the button appears
import os, sys, zipfile
from pathlib import Path

try:
    from google.colab import files
except ImportError:
    raise RuntimeError('Not running on Colab. Open this notebook at colab.research.google.com.')

REPO_DIR = Path('/content/dexwm_repro')
ZIP = Path('/content/dexwm_repro.zip')
if not (REPO_DIR / 'train.py').exists():
    if not ZIP.exists():
        print('Click "Choose Files" and select dexwm_repro.zip (from your presentation folder)')
        uploaded = files.upload()
        ZIP = Path('/content') / next(n for n in uploaded if n.endswith('.zip'))
    zipfile.ZipFile(ZIP).extractall('/content')
os.chdir(REPO_DIR)
sys.path.insert(0, str(REPO_DIR))
print('Repo ready at', Path.cwd())"""),

    CODE("""# 2. Install dependencies (keeps Colab's own CUDA PyTorch and NumPy)
# ManiSkill pins mplib==0.1.1, which has no build for Colab's Python 3.13. mplib is ManiSkill's optional
# motion planner and is not used here, so install ManiSkill's other dependencies explicitly, then
# ManiSkill itself with --no-deps.
!pip install -q torch_geometric sapien "pytorch-kinematics==0.7.6" trimesh h5py scipy pyyaml "imageio[ffmpeg]" matplotlib tqdm pytest dacite "gymnasium>=0.29.1" GitPython tabulate transforms3d IPython defusedxml nvidia-ml-py "tyro>=0.8.5" huggingface_hub
!pip install -q --no-deps mani_skill==3.0.1
os.environ['MS_SKIP_ASSET_DOWNLOAD_PROMPT'] = '1'
import torch
print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
assert torch.cuda.is_available(), 'No GPU: create the Colab server with a GPU (T4).'"""),

    CODE("""# 3. Quick check: model, hand kinematics and headless physics work on this machine (~1 min)
!python -m pytest -q -p no:cacheprovider tests/test_dpi_net.py tests/test_fk_alignment.py tests/test_sim_contact.py"""),

    CODE("""# 4. Collect pushing data in SAPIEN physics (paper budget: 100 trajectories per hand)
NUM_TRAJS = 100
EPOCHS = 80
!python data_collection/collect_push_box.py --config configs/push_box.yaml --hands ability_hand xhand --num-trajs {NUM_TRAJS} --steps 25 --out-dir data/push_box"""),

    CODE("""# 5. Train one world model on both hands. The best checkpoint is saved whenever validation improves.
!python train.py --config configs/push_box.yaml --data-dir data/push_box --out-dir checkpoints/push_box --mode cotrain_both --epochs {EPOCHS} --batch-size 16 --rollout-steps 5

import json
from IPython.display import Image, display
last = json.load(open('checkpoints/push_box/history_cotrain_both.json'))['history'][-1]
print(f"val MSE {last['val_mse']:.3e} vs 'box never moves' baseline {last['val_static_mse']:.3e} "
      f"-> {last['val_static_mse'] / last['val_mse']:.1f}x better")
display(Image('checkpoints/push_box/loss_curve_cotrain_both.png'))"""),

    CODE("""# 6. Package the model: download /content/dexwm_model.zip from the Colab file browser
import shutil
out = Path('/content/dexwm_model')
out.mkdir(exist_ok=True)
for f in Path('checkpoints/push_box').iterdir():
    shutil.copy(f, out / f.name)
shutil.make_archive('/content/dexwm_model', 'zip', out)
print('Ready: /content/dexwm_model.zip  ->', sorted(p.name for p in out.iterdir()))
print('Locally, unzip it into dexwm_repro/checkpoints/push_box/')
try:
    from google.colab import files
    files.download('/content/dexwm_model.zip')  # browser download (web Colab)
except Exception as e:
    print('Automatic download unavailable; use the Files panel instead.', e)"""),

]


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb["cells"] = list(CELLS)
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    }
    out = REPO_ROOT / "notebooks" / "dexwm_colab.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out))
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    build_notebook()
    build_zip()
