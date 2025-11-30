import os
from glob import glob
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset


def list_patient_dirs(data_dir, subset="HGG"):
    base = os.path.join(data_dir, subset)
    if not os.path.isdir(base):
        raise FileNotFoundError(base)
    return sorted([os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))])


def load_patient_modalities(patient_dir):
    # expect files like *_flair.nii, *_t1.nii, *_t1ce.nii, *_t2.nii, *_seg.nii
    modalities = {}
    for p in glob(os.path.join(patient_dir, "*.nii")):
        name = os.path.basename(p).lower()
        if "flair" in name:
            modalities['flair'] = nib.load(p).get_fdata()
        elif "t1ce" in name or "t1ce" in name:
            modalities['t1ce'] = nib.load(p).get_fdata()
        elif "t1.nii" in name and 't1ce' not in name:
            modalities['t1'] = nib.load(p).get_fdata()
        elif "t2" in name:
            modalities['t2'] = nib.load(p).get_fdata()
        elif "seg" in name:
            modalities['seg'] = nib.load(p).get_fdata()
    return modalities


def normalize_volume(vol):
    vol = vol.astype(np.float32)
    m = vol.mean()
    s = vol.std()
    if s == 0:
        return vol - m
    return (vol - m) / s


class Brats2DSlices(Dataset):
    """2D axial slice dataset. Each sample: 4-channel slice and integer mask per pixel.

    Keep it small by selecting a limited number of patients and skipping empty slices.
    """

    def __init__(self, data_dir, subset='HGG', max_patients=6, transforms=None):
        self.transforms = transforms
        patients = list_patient_dirs(data_dir, subset)
        patients = patients[:max_patients]
        self.slices = []  # tuples (img4ch HxW, mask HxW)
        for p in patients:
            mods = load_patient_modalities(p)
            if not all(k in mods for k in ('flair', 't1', 't1ce', 't2', 'seg')):
                continue
            flair = normalize_volume(mods['flair'])
            t1 = normalize_volume(mods['t1'])
            t1ce = normalize_volume(mods['t1ce'])
            t2 = normalize_volume(mods['t2'])
            seg = mods['seg'].astype(np.uint8)
            # unify labels to 0,1,2,3 -> mapping {0:0,1:1,2:2,4:3}
            seg_mapped = np.zeros_like(seg, dtype=np.uint8)
            seg_mapped[seg == 1] = 1
            seg_mapped[seg == 2] = 2
            seg_mapped[seg == 4] = 3
            # iterate slices along Z
            for z in range(flair.shape[2]):
                img = np.stack([flair[:, :, z], t1[:, :, z], t1ce[:, :, z], t2[:, :, z]], axis=0)
                mask = seg_mapped[:, :, z]
                if mask.sum() == 0:
                    continue
                self.slices.append((img.astype(np.float32), mask.astype(np.uint8)))

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        img, mask = self.slices[idx]
        # img: (4, H, W), mask: (H, W)
        if self.transforms:
            # transforms expect (C, H, W) or (H, W)
            # We need to apply same transform to both
            # Simple random flip/rotate implementation here to avoid complex deps
            if np.random.rand() > 0.5:
                # Horizontal flip
                img = np.flip(img, axis=2).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.rand() > 0.5:
                # Vertical flip
                img = np.flip(img, axis=1).copy()
                mask = np.flip(mask, axis=0).copy()
            if np.random.rand() > 0.5:
                # Rotate 90
                k = np.random.randint(1, 4)
                img = np.rot90(img, k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()
                
        return img, mask
