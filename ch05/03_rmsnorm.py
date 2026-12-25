# RMSNormを実装したファイルです。
# 入力の最後の次元でRMSを計算し、学習可能なgammaで正規化します。

import torch
import torch.nn as nn


# RMSNormは、各トークンの特徴ベクトルをRMSで割ってスケールをそろえます。
class RMSNorm(nn.Module):
    def __init__(self, x):
        # xは正規化する特徴次元数です。
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(x))
        self.eps = 1e-5

    def forward(self, x):
        # msとrmsは、最後の次元を1にした (.., 1) の形状です。
        x2 = x**2
        ms = x2.mean(dim=-1, keepdim=True)
        rms = torch.sqrt(ms + self.eps)
        # 二乗平均にepsを加えてsqrtし、gammaを掛けて正規化します。
        return self.gamma * x / rms