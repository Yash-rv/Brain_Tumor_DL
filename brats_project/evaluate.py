import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from brats_project.brats_dataset import Brats2DSlices
from brats_project.models.paper_model import PaperLikeNet
from brats_project.models.custom_model import ResUNet
from brats_project.utils import multiclass_metrics


def predict_model(model, loader, device):
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = torch.from_numpy(np.array(imgs)).to(device)
            out = model(imgs)
            out = out.argmax(dim=1).cpu().numpy()
            preds.append(out)
            trues.append(np.array(masks))
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    return preds, trues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--subset', default='HGG')
    parser.add_argument('--max-patients', type=int, default=4)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--which', choices=['paper', 'ours'], default='paper')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    ds = Brats2DSlices(args.data_dir, subset=args.subset, max_patients=args.max_patients)
    loader = DataLoader(ds, batch_size=4)

    if args.which == 'paper':
        model = PaperLikeNet()
    else:
        model = ResUNet()
    model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    model.to(device)

    preds, trues = predict_model(model, loader, device)
    metrics = multiclass_metrics(preds, trues, n_classes=4)
    print(metrics)

    import json
    import os
    os.makedirs(os.path.join('brats_project', 'results'), exist_ok=True)
    out_path = os.path.join('brats_project', 'results', f'{args.which}_metrics.json')
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {out_path}")


if __name__ == '__main__':
    main()
