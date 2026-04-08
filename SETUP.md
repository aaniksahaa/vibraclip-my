# VibraCLIP — Complete Setup & Run Guide

This document covers everything needed to go from a fresh machine to a running
training job, including the ChemBL/chemnet data pipeline.

---

## 1. Prerequisites

- Linux (tested on Ubuntu 22.04+)
- NVIDIA GPU with CUDA driver ≥ 12.1 (for GPU training)
- Conda / Miniconda installed
- `git` installed

---

## 2. Environment Setup

### Option A — Recommended: use the pinned conda environment (PyTorch 2.1.0 + CUDA 12.1)

This is the originally tested combination and is the safest choice.

```bash
# GPU machine
conda env create -f env_gpu.yml
conda activate vibraclip_gpu

# CPU-only machine
conda env create -f env_cpu.yml
conda activate vibraclip_cpu
```

> **Note:** If `conda env create` hangs on "Solving environment", try adding
> `--no-channel-priority` or switch to `mamba`:
> ```bash
> mamba env create -f env_gpu.yml
> ```

### Option B — Different PyTorch / CUDA version

If your driver requires a different CUDA version (e.g. CUDA 12.8 with
PyTorch 2.10), you must manually install the PyG extension packages that
match your exact combo. The conda env files will not do this correctly.

```bash
# 1. Create a base env
conda create -n vibraclip python=3.10 -y
conda activate vibraclip

# 2. Install PyTorch — pick the right CUDA tag from https://pytorch.org
#    Example for CUDA 12.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Install PyTorch Geometric
pip install torch_geometric

# 4. Install PyG extension packages — CRITICAL: the tag must match your
#    exact torch+cuda version (replace 2.10.0 and cu128 accordingly).
#    Check available versions at: https://data.pyg.org/whl/
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-$(python -c "import torch; print(torch.__version__.split('+')[0])")+$(python -c "import torch; print('cu' + torch.version.cuda.replace('.',''))" 2>/dev/null || echo cpu).html

# 5. Install remaining dependencies
pip install hydra-core wandb lmdb rich==13.6.0 scikit-learn \
            lightning optuna seaborn rdkit numpy pandas matplotlib \
            scipy tqdm
```

#### Verify the extensions loaded correctly

```bash
python -c "
import torch_scatter, torch_sparse, torch_cluster
print('torch_scatter:', torch_scatter.__version__)
print('torch_sparse :', torch_sparse.__version__)
print('torch_cluster:', torch_cluster.__version__)
"
```

All three must print a version string with your cuda tag (e.g. `2.1.2+pt210cu128`).
If the import raises an error or you see a `UserWarning` about a `.so` file, the
extension was built for a different CUDA version — force-reinstall:

```bash
# Find your exact tag
python -c "import torch; print(torch.__version__, torch.version.cuda)"
# e.g. prints: 2.10.0+cu128  12.8
# → tag is torch-2.10.0+cu128

pip install --force-reinstall torch_scatter torch_sparse torch_cluster \
    -f https://data.pyg.org/whl/torch-2.10.0+cu128.html
```

### Install the vibraclip package (both options)

```bash
cd /path/to/vibraclip
pip install -e .
```

---

## 3. Data Pipeline for ChemBL / chemnet

All commands are run from the `vibraclip/` directory.

### Step 1 — Convert CSVs to pickle

The raw chemnet data lives in long-format CSVs (one row per vibrational mode).
This script applies Lorentzian broadening to produce continuous spectra on a
500–4000 cm⁻¹ grid and writes a pickle in the format vibraclip expects.

```bash
python scripts/create_chembl_pickle.py \
    --data_dir /path/to/chemnet/data/chembl/processed/separate/1 \
    --output   ./data/chembl_ir_raman.pkl \
    --fwhm     10.0
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | *(required)* | Folder containing `smiles.csv`, `ir.csv`, `raman.csv` |
| `--output` | `./data/chembl_ir_raman.pkl` | Output pickle path |
| `--fwhm` | `10.0` | Lorentzian line-width in cm⁻¹ |

Expected output: `~7100 molecules` (a small number are skipped due to missing
spectra data).

### Step 2 — Build the LMDB

Converts the pickle into the graph+spectra LMDB used during training.
This step generates 3D conformers with RDKit, so it may take 10–30 minutes.

```bash
python create_chembl_lmdb.py
```

Output: `./data/chembl_ir_raman.lmdb`

The script reports `Filtered Graphs: N` at the end — these are molecules
where RDKit failed to embed a 3D conformer or the SMILES was invalid. This is
expected; typical filter rate is 5–15 %.

### Step 3 — Train

```bash
WANDB_MODE=disabled python main_ir_raman.py --config-name=config_chembl
```

Set `WANDB_MODE=disabled` to suppress all wandb prompts and avoid writing
offline run files. To use wandb normally, omit the env var and log in first
with `wandb login`.

---

## 4. Quick Run Options

All overrides are passed inline after `--config-name` — no need to edit the
yaml file. Multiple overrides can be combined freely.

### One-epoch smoke test

Useful to confirm the full pipeline runs before committing to a long training
run on a remote machine.

```bash
WANDB_MODE=disabled python main_ir_raman.py \
    --config-name=config_chembl \
    training.max_epochs=1
```

### Tuning batch size

`batch_size` is the single most important knob for fitting into GPU memory.
Start with `32` on a small GPU (≤ 8 GB) and scale up until you hit OOM.

```bash
# Small GPU (≤ 8 GB)
WANDB_MODE=disabled python main_ir_raman.py \
    --config-name=config_chembl \
    dataset.batch_size=32

# Mid-range GPU (~16 GB)
WANDB_MODE=disabled python main_ir_raman.py \
    --config-name=config_chembl \
    dataset.batch_size=64

# Large GPU (≥ 24 GB) — default in config is 128
WANDB_MODE=disabled python main_ir_raman.py \
    --config-name=config_chembl \
    dataset.batch_size=128
```

Alternatively, edit `configs/config_chembl.yaml` directly to make the change
permanent:

```yaml
dataset:
  batch_size: 32   # ← set once here instead of on every command
```

### One epoch + custom batch size (combined)

```bash
WANDB_MODE=disabled python main_ir_raman.py \
    --config-name=config_chembl \
    training.max_epochs=1 \
    dataset.batch_size=32
```

---

## 5. Retrieval Evaluation

After training, evaluate the best checkpoint with R@1/5/10 and MRR.

Set a custom run name during training so the checkpoint has a predictable path:

```bash
WANDB_MODE=disabled python main_ir_raman.py \
    --config-name=config_chembl \
    experiment.id=my_run
```

This saves the checkpoint to `checkpoints/my_run/my_run.ckpt`. Then evaluate
by passing the same name:

```bash
python evaluate.py \
    --run_name my_run \
    --db_path  data/chembl_ir_raman.lmdb \
    --split    test
```

Or point directly to any checkpoint file with `--checkpoint`:

```bash
python evaluate.py \
    --checkpoint checkpoints/my_run/my_run.ckpt \
    --db_path    data/chembl_ir_raman.lmdb \
    --split      test
```

Three retrieval tasks are reported — each in both directions (`mol→spec` and
`spec→mol`) plus their average:

| Task | Description |
|------|-------------|
| **Graph ↔ IR** | Given a molecule graph, retrieve its IR spectrum (and vice versa) |
| **Graph ↔ Raman** | Same for Raman |
| **Graph ↔ IR+Raman combined** | Geometric mean of all three pairwise similarities |

Output is printed to the terminal and saved as a JSON file next to the
checkpoint automatically.

### evaluate.py arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--run_name` | — | Experiment id used during training; resolves to `checkpoints/<name>/<name>.ckpt` |
| `--checkpoint` | — | Explicit `.ckpt` path — use this or `--run_name`, not both |
| `--db_path` | `./data/chembl_ir_raman.lmdb` | LMDB to evaluate on |
| `--data_root` | `./data` | Root dir for the PyG processed cache |
| `--split` | `test` | Which split: `test`, `val`, `train`, or `all` |
| `--batch_size` | `64` | Inference batch size — reduce if OOM |
| `--val_ratio` | `0.1` | Must match the ratio used during training |
| `--test_ratio` | `0.1` | Must match the ratio used during training |
| `--output` | auto | Custom path for the output JSON |
| `--device` | `cuda` | `cuda` or `cpu` |

### Evaluate on validation set (during dev)

```bash
python evaluate.py --run_name my_run --split val --batch_size 32
```

### Evaluate on full dataset

```bash
python evaluate.py --run_name my_run --split all --batch_size 32
```

---

## 6. Config Reference

The ChemBL config lives at `configs/config_chembl.yaml`. Key parameters:

```yaml
dataset:
  batch_size: 128       # reduce if CUDA OOM (32 / 64 / 128)
  val_ratio: 0.1
  test_ratio: 0.1
  transform: True       # expand edges to all-pairs (required by DimeNet++)

training:
  max_epochs: 200
  head_lr: 0.0004
  gnn_encoder_lr: 0.0004
  spectra_lr: 0.0004
  weight_decay: 0.1
  temperature: 141
  molecular_mass: True  # use mol mass as an anchoring feature
  loss_allpairs: True   # align IR↔Raman in addition to graph↔spectra

model:
  spectra_encoder:
    input_dim: 1750     # must match spectra_dim in create_chembl_lmdb.py
```

Any value can be overridden on the command line without touching the file:

```bash
WANDB_MODE=disabled python main_ir_raman.py \
    --config-name=config_chembl \
    dataset.batch_size=64 \
    training.max_epochs=50 \
    training.head_lr=0.001
```

---

## 7. Common Errors & Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `UserWarning: Could not load _version_cuda.so` | PyG extension built for wrong CUDA | Force-reinstall from correct PyG whl (see §2) |
| `ImportError: 'radius_graph' requires 'torch-cluster'` | `torch-cluster` not installed | `pip install torch_cluster -f https://data.pyg.org/whl/torch-<ver>+<cu>.html` |
| `ImportError: 'SparseTensor' requires 'torch-sparse'` | `torch-sparse` missing or wrong build | Same as above for `torch_sparse` |
| `TypeError: ReduceLROnPlateau got unexpected keyword 'verbose'` | PyTorch ≥ 2.4 removed this arg | Already patched in this repo |
| `UnpicklingError: Weights only load failed` | PyTorch ≥ 2.6 changed `torch.load` default | Already patched (`weights_only=False`) |
| `CUDA out of memory` (training) | Batch too large for GPU | Pass `dataset.batch_size=32` on the command line |
| `CUDA out of memory` (evaluation) | Inference batch too large | Pass `--batch_size 32` to `evaluate.py` |
| `KeyError: '<atom>'` during LMDB creation | Atom type not in the supported set | Add the symbol to `CHEMBL_ATOM_TYPES` in `create_chembl_lmdb.py` |
| `Filtered Graphs` count very high | Many SMILES failing 3D embedding | Normal for drug-like molecules; rates above ~15 % may warrant investigation |

---

## 8. Atom Types

The ChemBL pipeline supports these 14 elements (defined in `create_chembl_lmdb.py`):

```
H  C  N  O  F  S  Cl  Br  P  Si  B  Se  Na  K
```

If your dataset contains additional elements, add them to `CHEMBL_ATOM_TYPES`
in `create_chembl_lmdb.py` **before** running Step 2 and delete any existing
`./data/chembl_ir_raman.lmdb` and `./data/processed/` so they are regenerated.

---

## 9. Output Files

| Path | Contents |
|------|----------|
| `data/chembl_ir_raman.pkl` | Broadened spectra + SMILES pickle (Step 1 output) |
| `data/chembl_ir_raman.lmdb` | Graph + spectra database (Step 2 output) |
| `data/processed/chembl_ir_raman_data.pt` | PyG in-memory cache (auto-generated on first load) |
| `checkpoints/vibraclip_chembl/` | Best model checkpoint saved during training |
| `checkpoints/vibraclip_chembl/eval_test_<ckpt>.json` | Retrieval metrics from `evaluate.py` |
| `wandb/` | Local wandb logs (only present if `WANDB_MODE` is not `disabled`) |
