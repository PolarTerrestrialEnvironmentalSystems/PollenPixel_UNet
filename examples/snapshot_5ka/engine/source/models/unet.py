# models/unet.py
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv3x3(cin, cout):
    return nn.Conv2d(cin, cout, 3, padding=1, bias=False)

class SE(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c//r, 1)
        self.fc2 = nn.Conv2d(c//r, c, 1)
    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = conv3x3(c_in, c_out)
        self.gn1 = nn.GroupNorm(8, c_out)
        self.conv2 = conv3x3(c_out, c_out)
        self.gn2 = nn.GroupNorm(8, c_out)
        self.proj = nn.Conv2d(c_in, c_out, 1) if c_in!=c_out else nn.Identity()
        self.se = SE(c_out)
    def forward(self, x):
        h = F.relu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        x = self.proj(x)
        return F.relu(self.se(h + x))

class Down(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ResBlock(c_in, c_out)
    def forward(self, x): return self.block(self.pool(x))

class Up(nn.Module):
    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.up = nn.ConvTranspose2d(c_in, c_in//2, 2, stride=2)
        self.block = ResBlock(c_in//2 + c_skip, c_out)
    def forward(self, x, skip):
        x = self.up(x)
        # pad if needed
        if x.shape[-1]!=skip.shape[-1] or x.shape[-2]!=skip.shape[-2]:
            x = F.pad(x, (0, skip.shape[-1]-x.shape[-1], 0, skip.shape[-2]-x.shape[-2]))
        x = torch.cat([x, skip], dim=1)
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_ch=12, classes=15, base=64):
        super().__init__()
        self.enc1 = ResBlock(in_ch, base)
        self.enc2 = Down(base, base*2)
        self.enc3 = Down(base*2, base*4)
        self.enc4 = Down(base*4, base*8)
        self.bot  = ResBlock(base*8, base*16)
        self.up4  = Up(base*16, base*8, base*8)
        self.up3  = Up(base*8,  base*4, base*4)
        self.up2  = Up(base*4,  base*2, base*2)
        self.up1  = Up(base*2,  base,   base)
        self.out  = nn.Conv2d(base, classes, 1)
    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        b  = self.bot(s4)
        x  = self.up4(b, s4)
        x  = self.up3(x, s3)
        x  = self.up2(x, s2)
        x  = self.up1(x, s1)
        return self.out(x)
