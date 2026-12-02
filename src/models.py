import torch, torch.nn as nn, torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride, k=9, p_drop=0.1):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, padding=k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, stride=stride, padding=k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(p_drop)
        self.skip = nn.Sequential(nn.MaxPool1d(stride, ceil_mode=True) if stride > 1 else nn.Identity(),
                                  nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity())

    def forward(self, x):
        y = self.drop(F.relu(self.b1(self.c1(x))))
        y = self.b2(self.c2(y))
        s = self.skip(x)
        if s.shape[-1] != y.shape[-1]:
            s = s[..., :y.shape[-1]]
        return F.relu(y + s)


class ResNet1d(nn.Module):
    """Compact 1D ResNet (Ribeiro et al. 2020 style), input (B,12,1000) @100 Hz."""
    def __init__(self, n_out=6, width=(32, 64, 96, 128), p_drop=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, width[0], 15, stride=2, padding=7, bias=False),
                                  nn.BatchNorm1d(width[0]), nn.ReLU())
        blocks, c = [], width[0]
        for w in width:
            blocks.append(ResBlock(c, w, 2, p_drop=p_drop)); c = w
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(c, n_out)

    def embed(self, x):
        h = self.blocks(self.stem(x))
        return torch.cat([h.mean(-1)], 1)

    def forward(self, x):
        return self.head(self.embed(x))
