import os
import torch
import numpy as np
from sklearn.metrics import confusion_matrix


def save_checkpoint(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def compute_dice(pred, truth, eps=1e-6):
    # expected pred,truth are binary arrays 0/1
    p = pred.astype(np.bool_)
    t = truth.astype(np.bool_)
    intersect = (p & t).sum()
    return (2.0 * intersect) / (p.sum() + t.sum() + eps)


def multiclass_metrics(pred_mask, true_mask, n_classes=4):
    # returns per-class dice and overall accuracy, sensitivity, specificity
    metrics = {}
    pred_flat = pred_mask.flatten()
    true_flat = true_mask.flatten()
    metrics['accuracy'] = (pred_flat == true_flat).mean()
    per_class = {}
    class_names = {1: 'necrotic', 2: 'edema', 3: 'enhancing'}
    for c in range(1, n_classes):
        p = (pred_mask == c).astype(np.uint8)
        t = (true_mask == c).astype(np.uint8)
        dice = compute_dice(p, t)
        # sensitivity = TP/(TP+FN)
        tp = ((p == 1) & (t == 1)).sum()
        fn = ((p == 0) & (t == 1)).sum()
        fp = ((p == 1) & (t == 0)).sum()
        tn = ((p == 0) & (t == 0)).sum()
        sens = tp / (tp + fn + 1e-6)
        spec = tn / (tn + fp + 1e-6)
        label = class_names.get(c, str(c))
        per_class[label] = {'dice': float(dice), 'sensitivity': float(sens), 'specificity': float(spec)}
    metrics['per_class'] = per_class
    return metrics
