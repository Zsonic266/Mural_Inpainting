# Mural Restoration Project

This repository contains a Windows-native PyTorch pipeline for mural restoration. It includes the training script, the model architecture, the dataset loader, and a notebook for inspection and inference.

## Repository Structure

- `train_windows.py` - training entrypoint
- `src/models/pytorch_architecture.py` - generator and discriminator definitions
- `src/data/windows_dataset.py` - paired image/mask dataset loader and synthetic damage generation
- `notebooks/pytorch_restoration_demo.ipynb` - notebook for inspection and inference
- `requirements.txt` - Python dependencies

## Dataset Layout

Store the dataset locally in the following structure:

```text
data/mural_dh/images
data/mural_dh/masks
```

The dataset, checkpoints, and generated runs are ignored by git.

## Environment Setup

The project is intended to run in the `new1_arch` conda environment on Windows.

```powershell
pip install -r requirements.txt
```

## Quick Check

```powershell
python -m py_compile train_windows.py src\models\pytorch_architecture.py src\data\windows_dataset.py
```

## Training

```powershell
python train_windows.py
```

By default, training reads from `data/mural_dh` and writes checkpoints to `checkpoints/`.

## Notebook

Use `notebooks/pytorch_restoration_demo.ipynb` to inspect a checkpoint and run inference on sample mural crops.
