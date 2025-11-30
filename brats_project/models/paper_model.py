import torch
import torch.nn as nn


class MultiScaleBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.branch3 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.branch5 = nn.Conv2d(in_ch, out_ch, kernel_size=5, padding=2)
        self.branch7 = nn.Conv2d(in_ch, out_ch, kernel_size=7, padding=3)
        self.bn = nn.BatchNorm2d(out_ch * 3)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        b7 = self.branch7(x)
        out = torch.cat([b3, b5, b7], dim=1)
        out = self.bn(out)
        return self.act(out)


class PaperLikeNet(nn.Module):
    """A compact multi-scale CNN for 2D segmentation.

    This is a simplified reproduction of the paper's multiscale idea.
    """

    def __init__(self, in_ch=4, n_classes=4, base_filters=16):
        super().__init__()
        self.ms1 = MultiScaleBlock(in_ch, base_filters)
        self.conv1 = nn.Conv2d(base_filters * 3, base_filters * 2, kernel_size=3, padding=1)
        self.ms2 = MultiScaleBlock(base_filters * 2, base_filters * 2)
        self.conv2 = nn.Conv2d(base_filters * 2 * 3, base_filters * 4, kernel_size=3, padding=1)
        self.head = nn.Sequential(
            nn.Conv2d(base_filters * 4, base_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_filters * 2, n_classes, kernel_size=1)
        )

    def forward(self, x):
        x = self.ms1(x)
        x = self.conv1(x)
        x = self.ms2(x)
        x = self.conv2(x)
        x = self.head(x)
        return x
