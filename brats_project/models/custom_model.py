import torch
import torch.nn as nn


class ConvBnRelu(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1):
        super().__init__(nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=padding),
                         nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = ConvBnRelu(ch, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        r = self.conv1(x)
        r = self.conv2(r)
        r = self.bn(r)
        return self.act(x + r)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBnRelu(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBnRelu(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle padding issues if shapes don't match perfectly
        diffY = skip.size()[2] - x.size()[2]
        diffX = skip.size()[3] - x.size()[3]
        if diffX > 0 or diffY > 0:
            x = nn.functional.pad(x, [diffX // 2, diffX - diffX // 2,
                                      diffY // 2, diffY - diffY // 2])
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class ResUNet(nn.Module):
    def __init__(self, in_ch=4, n_classes=4, base=16):
        super().__init__()
        self.enc1 = ConvBnRelu(in_ch, base)
        self.res1 = ResidualBlock(base)
        self.down1 = Down(base, base * 2)
        self.res2 = ResidualBlock(base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.res3 = ResidualBlock(base * 4)

        # Attention Gates
        self.att2 = AttentionBlock(F_g=base * 4, F_l=base * 2, F_int=base * 2)
        self.up2 = Up(base * 4, base * 2)
        self.res_up2 = ResidualBlock(base * 2)

        self.att1 = AttentionBlock(F_g=base * 2, F_l=base, F_int=base)
        self.up1 = Up(base * 2, base)
        self.res_up1 = ResidualBlock(base)

        self.outc = nn.Conv2d(base, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.enc1(x)
        x1 = self.res1(x1)
        x2 = self.down1(x1)
        x2 = self.res2(x2)
        x3 = self.down2(x2)
        x3 = self.res3(x3)

        # Decoder with Attention
        # x3 is the gating signal for x2
        # We need to upsample x3 first to match x2 spatial dim for the attention gate?
        # Actually standard Attention U-Net uses the upsampled signal as gate.
        # But here my Up block does upsampling + concat.
        # Let's adjust:
        # 1. Upsample x3 -> u2_pre
        # 2. Attn(g=u2_pre, x=x2) -> x2_att
        # 3. Concat(u2_pre, x2_att) -> ...
        
        # To keep it simple with existing Up block structure, I will modify Up to take the attention-filtered skip.
        
        # Manual upsampling for gate signal
        u2_pre = nn.functional.interpolate(x3, scale_factor=2, mode='bilinear', align_corners=True)
        # Handle padding for gate if needed (skip for now assuming power of 2 shapes)
        
        x2_att = self.att2(g=u2_pre, x=x2)
        u2 = self.up2(x3, x2_att) # Up block does the upsampling of x3 again internally, that's fine.
        u2 = self.res_up2(u2)

        u1_pre = nn.functional.interpolate(u2, scale_factor=2, mode='bilinear', align_corners=True)
        x1_att = self.att1(g=u1_pre, x=x1)
        u1 = self.up1(u2, x1_att)
        u1 = self.res_up1(u1)
        
        return self.outc(u1)
