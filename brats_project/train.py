import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
from brats_project.brats_dataset import Brats2DSlices
from brats_project.models.paper_model import PaperLikeNet
from brats_project.models.custom_model import ResUNet
from brats_project.utils import save_checkpoint
import numpy as np


class DiceLoss(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.n_classes = n_classes

    def forward(self, inputs, targets):
        # inputs: (B, C, H, W) logits
        # targets: (B, H, W) long
        inputs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=self.n_classes).permute(0, 3, 1, 2).float()
        
        # Skip background (class 0) if desired, but usually we average all
        # Let's average over classes 1,2,3 (tumor regions) more heavily? 
        # For simplicity, average all.
        
        intersection = (inputs * targets_one_hot).sum(dim=(2, 3))
        union = inputs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        
        dice = (2. * intersection + 1e-6) / (union + 1e-6)
        return 1 - dice.mean()

def train_one_epoch(model, loader, opt, device):
    model.train()
    total_loss = 0.0
    ce = nn.CrossEntropyLoss()
    dc = DiceLoss(n_classes=4)
    
    for imgs, masks in loader:
        imgs = torch.from_numpy(np.array(imgs)).to(device)
        masks = torch.from_numpy(np.array(masks)).long().to(device)
        preds = model(imgs)
        
        loss = ce(preds, masks) + dc(preds, masks)
        
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--subset', default='HGG')
    parser.add_argument('--max-patients', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    # Enable transforms by passing True (the dataset class checks if self.transforms is not None)
    # We passed 'transforms=None' in previous code, now we pass 'transforms=True' effectively
    # Wait, the dataset init signature is: def __init__(self, data_dir, subset='HGG', max_patients=6, transforms=None):
    # And usage: if self.transforms: ...
    # So passing True works if we change the init call.
    
    ds = Brats2DSlices(args.data_dir, subset=args.subset, max_patients=args.max_patients, transforms=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    # instantiate both models
    paper = PaperLikeNet(in_ch=4, n_classes=4)
    ours = ResUNet(in_ch=4, n_classes=4)
    paper.to(device)
    ours.to(device)
    
    # save small architecture summaries
    import json
    os.makedirs(os.path.join('brats_project', 'results'), exist_ok=True)

    def summarize_model(m):
        conv_layers = []
        residual_start = None
        attention_count = 0
        for i, mod in enumerate(m.modules()):
            if mod.__class__.__name__ == 'Conv2d':
                k = getattr(mod, 'kernel_size', None)
                conv_layers.append(k if k is not None else None)
            if residual_start is None and mod.__class__.__name__ == 'ResidualBlock':
                residual_start = i
            if mod.__class__.__name__ == 'AttentionBlock':
                attention_count += 1
        return {
            'n_conv_layers': len(conv_layers),
            'conv_kernel_sizes': conv_layers,
            'residual_start_module_index': residual_start,
            'attention_gates': attention_count
        }

    arch = {'paper': summarize_model(paper), 'ours': summarize_model(ours)}
    with open(os.path.join('brats_project', 'results', 'architectures.json'), 'w') as f:
        json.dump(arch, f, indent=2)

    opt_p = torch.optim.Adam(paper.parameters(), lr=1e-3)
    opt_o = torch.optim.Adam(ours.parameters(), lr=1e-3)

    for epoch in range(args.epochs):
        lp = train_one_epoch(paper, loader, opt_p, device)
        lo = train_one_epoch(ours, loader, opt_o, device)
        print(f"Epoch {epoch+1}/{args.epochs} - paper loss: {lp:.4f}  ours loss: {lo:.4f}")
        save_checkpoint(paper, os.path.join('brats_project', 'checkpoints', f'paper_epoch{epoch+1}.pth'))
        save_checkpoint(ours, os.path.join('brats_project', 'checkpoints', f'ours_epoch{epoch+1}.pth'))

    print('Training finished. Checkpoints saved in brats_project/checkpoints')


if __name__ == '__main__':
    main()
