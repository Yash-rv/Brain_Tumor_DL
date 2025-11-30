BRATS Small-Scale Experiments

This folder contains a minimal PyTorch implementation to reproduce a paper-style multiscale CNN and a custom ResUNet variant. It's configured to run on a very small subset of the BraTS dataset so you can iterate on a low-power machine.

Quick start (from workspace root):

```powershell
& "D:/Yash/Sem 7/DL Projett/.venv/Scripts/python.exe" -m pip install -r "brats_project/requirements.txt"
& "D:/Yash/Sem 7/DL Projett/.venv/Scripts/python.exe" "brats_project/train.py" --data-dir "DataSet" --max-patients 4 --epochs 4
```

Outputs:
- `checkpoints/`
- `results/` (metrics and plots)

Notes:
- The loader uses 2D axial slices (4-channel input: FLAIR, T1, T1c, T2).
- Default runs are intentionally tiny to be fast on low-end machines.
