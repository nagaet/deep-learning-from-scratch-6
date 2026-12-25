# SiLUとSwiGLUを実装したファイルです。
# SwiGLUは2つの線形変換の結果をSiLUでゲートし、元の次元に戻します。

import torch
import torch.nn as nn
import torch.nn.functional as F


def silu(x):
    # SiLUは x * sigmoid(x) で、入力の値に応じたゲートをかけます。
    return x * torch.sigmoid(x)

# SwiGLUは、W/Vの出力をF.silu(a) * bで掛け合わせ、Oで出力次元に戻します。
class SwiGLU(nn.Module):
    def __init__(self, x_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            # hidden_dimを省略した場合は、x_dimの8/3を切り捨てた値を使います。
            hidden_dim = int(x_dim * 8 / 3)

        self.W = nn.Linear(x_dim, hidden_dim, bias=False)
        self.V = nn.Linear(x_dim, hidden_dim, bias=False)
        self.O = nn.Linear(hidden_dim, x_dim, bias=False)

    def forward(self, x):
        # 入力と出力の最後の次元はx_dimで、aとbはhidden_dimになります。
        a = self.W(x)
        b = self.V(x)

        gated = F.silu(a) * b
        out = self.O(gated)
        return out