# SGDとAdamWの最適化アルゴリズムを実装するファイルです。
# import時にはデモを実行せず、直接実行したときだけ線形モデルを学習します。

import torch
from torch.optim.optimizer import Optimizer


# SGDは、学習率と勾配を使って各パラメータを更新する最適化器です。
class SGD(Optimizer):
    def __init__(self, params, lr=0.01):
        defaults = {'lr': lr}
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            lr = group['lr']

            for p in group['params']:
                if p.grad is None:
                    continue

                p.data = p.data - lr * p.grad.data


# AdamWは、1次モーメント・2次モーメント・バイアス補正・重み減衰を使って更新します。
class AdamW(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = {"lr": lr,
                    "betas": betas,
                    "eps": eps,
                    "weight_decay": weight_decay}
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group['betas']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data
                state = self.state[p]

                # mとvはパラメータと同じ形状で、ステップ数と共に状態に保持します。
                if len(state) == 0:
                    state['t'] = 0
                    state['m'] = torch.zeros_like(p.data)
                    state['v'] = torch.zeros_like(p.data)

                state['t'] += 1
                t = state['t']

                # 1次モーメントと2次モーメントの更新
                m, v = state['m'], state['v']
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad**2
                state['m'], state['v'] = m, v

                # バイアス補正
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)

                lr, eps, wd = group['lr'], group['eps'], group['weight_decay']
                # パラメータ更新
                p.data = p.data - lr * m_hat / (v_hat.sqrt() + eps) - lr * wd * p.data


# 直接実行したときだけ、ダミーデータで学習結果を確認します。
if __name__ == "__main__":
    torch.manual_seed(0)

    # シンプルな線形モデル
    model = torch.nn.Linear(2, 1)
    # optimizer = AdamW(model.parameters(), lr=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    # ダミーデータで学習
    x = torch.tensor([[1.0, 2.0]])
    y = torch.tensor([[3.0]])

    # 5ステップ学習してlossの減少を確認
    for step in range(5):
        output = model(x)
        loss = (output - y).pow(2).mean()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        print(f"Step {step}: loss = {loss.item():.4f}")
