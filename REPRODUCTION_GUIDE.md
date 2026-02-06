# GeoSolv: Reproduction Guide

A complete guide to reproducing the GeoSolv model for predicting ionic conductivity and viscosity of chemical mixtures.

## Project Overview

**GeoSolv** is a Set-SE(3) Equivariant Graph Neural Network based on the GeoMix architecture with an Arrhenius readout head for physics-informed temperature dependence modeling.

### Key Features
- SE(3)-equivariant molecular encoding with EGNN or TFN
- Geometric Interaction Layers (GIL) for inter-molecular interactions
- Arrhenius-constrained readout for physics-informed predictions
- Support for multi-component mixture property prediction

## Prerequisites

### Environment Setup

Use the existing Geomix conda environment or create a new one:

```bash
# Create environment
conda create -n Geomix python=3.9 -y
conda activate Geomix

# Install PyTorch
pip install torch torchvision torchaudio

# Install PyTorch Geometric
pip install torch_geometric
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.6.0+cpu.html

# Install other dependencies
pip install e3nn rdkit numpy pandas scipy tqdm
```

## Project Structure

```
GeoMix_CheMixHub/
├── chemixhub/                  # Cloned CheMixHub repository
│   └── datasets/
│       └── ionic-liquids/
│           └── processed_data/
│               ├── compounds.csv
│               └── processed_IlThermoData.csv
├── data/
│   ├── chemixhub_dataset.py    # PyTorch Dataset class
│   └── ionic_liquids_conformers.npz  # Generated conformers
├── models/
│   ├── geosol_model.py         # Main GeoSolv model
│   ├── arrhenius_head.py       # Physics-informed readout heads
│   ├── modules/
│   │   └── EGNN.py            # E(n) Equivariant GNN
│   └── utils/
│       ├── TFN.py             # Tensor Field Network
│       ├── GIL_sc.py          # Geometric Interaction Layer
│       ├── mlp.py             # MLP utilities
│       ├── transformer.py     # Transformer module
│       └── ...
├── scripts/
│   └── generate_conformers.py  # 3D conformer generation
├── checkpoints/                # Saved model checkpoints
├── train.py                    # Training script
└── REPRODUCTION_GUIDE.md       # This file
```

## Step 1: Clone CheMixHub Dataset

```bash
mkdir -p /path/to/GeoMix_CheMixHub
cd /path/to/GeoMix_CheMixHub
git clone https://github.com/chemcognition-lab/chemixhub.git
```

### Dataset Statistics

**Ionic Liquids Dataset (ILThermo):**
- Total data points: 116,896
  - Electrical conductivity: 40,904 points
  - Viscosity: 75,992 points
- Unique compounds: 1,062 (salts and solvents)

**Data Format:**
- `compounds.csv`: compound_id, name, smiles, salt (boolean)
- `processed_IlThermoData.csv`: Temperature (K), value (log-transformed), property, cmp_ids, cmp_mole_fractions

## Step 2: Generate 3D Conformers

The conformer generation script uses RDKit's ETKDG algorithm to generate 3D molecular structures.

```bash
cd /path/to/GeoMix_CheMixHub
python scripts/generate_conformers.py
```

**What it does:**
1. Loads SMILES from `compounds.csv`
2. Generates 3D conformers using ETKDG
3. Optimizes with MMFF94 force field
4. Extracts atomic coordinates, numbers, and bonds
5. Saves to `data/ionic_liquids_conformers.npz`

**Output:** `ionic_liquids_conformers.npz` containing:
- `compound_ids`: Array of compound IDs
- `coordinates`: 3D atomic coordinates
- `atomic_numbers`: Atomic numbers for each atom
- `edge_index`: Bond connectivity
- `edge_attr`: Bond types
- `is_salt`: Boolean flag for ionic compounds

**Success Rate:** ~99.6% (1058/1062 compounds)

## Step 3: Model Architecture

### GeoSolv Architecture

```
Input: Molecular graphs with 3D coordinates
    │
    ▼
┌───────────────────────────────────────┐
│  Molecular Encoder (EGNN or TFN)      │
│  - SE(3)-equivariant message passing  │
│  - Learns atomic representations      │
└───────────────────────────────────────┘
    │
    ▼
┌───────────────────────────────────────┐
│  Geometric Interaction Layers (GIL)   │
│  - Inter-molecular interactions       │
│  - Frame-based transformations        │
└───────────────────────────────────────┘
    │
    ▼
┌───────────────────────────────────────┐
│  Transformer                          │
│  - Aggregates molecular features      │
│  - Handles variable mixture sizes     │
└───────────────────────────────────────┘
    │
    ▼
┌───────────────────────────────────────┐
│  Arrhenius Readout Head               │
│  - Predicts Ea and ln(A)             │
│  - Combines with temperature          │
│  - Output: ln(property)               │
└───────────────────────────────────────┘
```

### Arrhenius Equation

The Arrhenius readout enforces physics-informed temperature dependence:

```
ln(k) = ln(A) - Ea / (R * T)
```

Where:
- k: property value (conductivity or viscosity)
- A: pre-exponential factor (learned)
- Ea: activation energy (learned)
- R: gas constant (8.314 J/(mol·K))
- T: temperature (K)

### Available Readout Types

1. **arrhenius**: Pure Arrhenius equation
2. **vft**: Vogel-Fulcher-Tammann equation (for glass-forming liquids)
3. **combined**: Arrhenius + learned correction
4. **direct**: Direct MLP prediction (no physics constraints)

## Step 4: Training

### Basic Training Command

```bash
python train.py \
    --property conductivity \
    --epochs 100 \
    --batch_size 32 \
    --hidden_dim 64 \
    --encoder EGNN \
    --readout arrhenius \
    --device cpu
```

### Full Argument Reference

```
Data:
  --property          Property to predict: conductivity | viscosity
  --max_samples       Maximum samples (None for all)

Model:
  --encoder           Molecular encoder: EGNN | TFN
  --readout           Readout head: arrhenius | vft | combined | direct
  --hidden_dim        Hidden dimension (default: 64)
  --num_layers        Encoder layers (default: 4)
  --num_gil_layers    GIL layers (default: 3)

Training:
  --epochs            Number of epochs (default: 100)
  --batch_size        Batch size (default: 32)
  --lr                Learning rate (default: 1e-4)
  --weight_decay      Weight decay (default: 1e-12)
  --seed              Random seed (default: 42)

Device:
  --device            cpu | cuda | mps

Logging:
  --log_interval      Log every N batches (default: 10)
  --eval_interval     Evaluate every N epochs (default: 5)
  --save_dir          Checkpoint directory (default: ./checkpoints)
```

### Example: Small-Scale Validation

```bash
python train.py \
    --property conductivity \
    --max_samples 500 \
    --epochs 5 \
    --batch_size 16 \
    --hidden_dim 32 \
    --num_layers 2 \
    --num_gil_layers 1 \
    --device cpu \
    --save_dir ./checkpoints/test_run
```

### Example: Full Training

```bash
python train.py \
    --property conductivity \
    --epochs 500 \
    --batch_size 64 \
    --hidden_dim 64 \
    --num_layers 4 \
    --num_gil_layers 3 \
    --encoder EGNN \
    --readout arrhenius \
    --device cpu \
    --save_dir ./checkpoints/conductivity_full
```

## Step 5: Evaluation Metrics

The training script reports:
- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error
- **R**: Pearson correlation coefficient
- **Spearman ρ**: Spearman rank correlation

Results are saved to `{save_dir}/results.json`.

## Troubleshooting

### Issue: Tensor dimension mismatch in EGNN

**Error:** `RuntimeError: Tensors must have same number of dimensions: got 2 and 3`

**Cause:** The dataset outputs 2D edge_attr but EGNN expected 1D.

**Fix:** Modified `models/modules/EGNN.py` line 28:
```python
# Before:
msg = torch.cat([node_feat[row], node_feat[col], edge_attr.unsqueeze(-1), dist], dim=-1)

# After:
if edge_attr.dim() == 1:
    edge_attr = edge_attr.unsqueeze(-1)
msg = torch.cat([node_feat[row], node_feat[col], edge_attr, dist], dim=-1)
```

### Issue: torch.load security error

**Error:** `WeightsUnpickler error: Unsupported global`

**Cause:** PyTorch 2.6+ changed default `weights_only=True`.

**Fix:** Use `torch.load(path, weights_only=False)` for trusted checkpoints.

### Issue: MPS device not working with PyTorch Geometric

**Cause:** PyTorch Geometric doesn't fully support MPS backend.

**Fix:** Use `--device cpu` for training.

### Issue: RDKit conformer generation failures

Some SMILES may fail to embed (complex structures, invalid SMILES).

**Solution:** The script handles failures gracefully and reports success rate.

## Files Reference

### Core Implementation Files

| File | Description |
|------|-------------|
| `train.py` | Main training script |
| `data/chemixhub_dataset.py` | Dataset and DataLoader |
| `models/geosol_model.py` | GeoSolv model architecture |
| `models/arrhenius_head.py` | Physics-informed readout heads |
| `models/modules/EGNN.py` | E(n) Equivariant GNN |
| `scripts/generate_conformers.py` | 3D conformer generation |

### Utility Modules (from GeoMix)

| File | Description |
|------|-------------|
| `models/utils/mlp.py` | MLP building blocks |
| `models/utils/transformer.py` | Transformer module |
| `models/utils/GIL_sc.py` | Geometric Interaction Layer |
| `models/utils/TFN.py` | Tensor Field Network |
| `models/utils/frame_building_sc.py` | Frame construction |
| `models/utils/edge_index_gen.py` | Inter-graph edge generation |
| `models/utils/scatter.py` | Scatter operations |

## Citation

If using this code, please cite:

```bibtex
@article{geomix2024,
  title={GeoMix: Geometric Deep Learning for Mixture Property Prediction},
  author={...},
  journal={...},
  year={2024}
}

@article{chemixhub2024,
  title={CheMixHub: A Benchmark for Chemical Mixture Property Prediction},
  author={...},
  journal={...},
  year={2024}
}
```

---

*Generated during reproduction of GeoMix with CheMixHub dataset.*
