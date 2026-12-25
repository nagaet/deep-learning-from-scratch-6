# RoPE、SwiGLU、GPTを組み合わせた改善版のTransformer実装です。
# import時にはデモを実行せず、直接実行したときだけモデルを構築してロジット形状を表示します。

import torch
import torch.nn as nn
import torch.nn.functional as F


# RoPEは、位置に応じた回転でQとKに位置情報を与える層です。
class RoPE(nn.Module):
    def __init__(self, theta, key_dim, max_context_len):
        super().__init__()
        assert key_dim % 2 == 0
        half = key_dim // 2

        half_ids = torch.arange(0, half)
        inv_freq = 1.0 / (theta ** ( (2.0 * half_ids) / key_dim ))  # (half,)

        positions = torch.arange(max_context_len)  # (max_context_len,)
        angles = positions[:, None] * inv_freq[None, :]  # (max_context_len, half)

        cos = torch.cos(angles)  # (max_context_len, half)
        sin = torch.sin(angles)  # (max_context_len, half)

        self.register_buffer("cos_cache", cos)
        self.register_buffer("sin_cache", sin)

    def forward(self, x):
        # xの形状は (バッチサイズ, ヘッド数, トークン数, key_dim) です。
        batch_size, num_head, context_len, key_dim = x.shape

        input_dtype = x.dtype
        x = x.float()

        cos = self.cos_cache[:context_len]
        sin = self.sin_cache[:context_len]

        x_even = x[..., 0::2]
        x_odd  = x[..., 1::2]

        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd  = x_even * sin + x_odd * cos

        out = torch.stack([x_rot_even, x_rot_odd], dim=-1)
        out = out.reshape(batch_size, num_head, context_len, key_dim)

        return out.to(input_dtype)


# MultiHeadAttentionは、複数ヘッドでQ/K/Vを作り、因果マスク付きAttentionを計算します。
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, n_head, head_dim, rope=None):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        E, H, D = embed_dim, n_head, head_dim

        self.W_q = nn.Linear(E, H*D, bias=False)
        self.W_k = nn.Linear(E, H*D, bias=False)
        self.W_v = nn.Linear(E, H*D, bias=False)
        self.W_o = nn.Linear(H*D, E, bias=False)

        self.rope = rope

    def forward(self, x):
        # xの形状は (バッチサイズ, トークン数, 埋め込み次元) です。
        B, C, E = x.shape
        H, D = self.n_head, self.head_dim

        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Q/K/Vを (バッチサイズ, ヘッド数, トークン数, head_dim) に整えます。
        Q = Q.view(B, C, H, D).transpose(1, 2)
        K = K.view(B, C, H, D).transpose(1, 2)
        V = V.view(B, C, H, D).transpose(1, 2)

        # RoPE
        if self.rope is not None:
            Q = self.rope(Q)
            K = self.rope(K)

        # QとKの内積をスケールし、因果マスクとsoftmaxで注意重みを作ります。
        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / (D ** 0.5)

        mask = torch.tril(torch.ones(C, C, device=scores.device))
        scores = scores.masked_fill(mask == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        hidden = torch.matmul(weights, V)

        # 各ヘッドの結果を結合し、元の埋め込み次元に戻します。
        hidden = hidden.transpose(1, 2).contiguous()
        hidden = hidden.view(B, C, H * D)
        output = self.W_o(hidden)
        return output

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

        gated = F.silu(a) * b  # silu(a) * b
        out = self.O(gated)
        return out

# Blockは、正規化・Attention・SwiGLUを残差接続で組み合わせたTransformerの1層です。
class Block(nn.Module):
    def __init__(self, embed_dim, n_head, ff_dim, rope=None):
        super().__init__()
        head_dim = embed_dim // n_head
        self.norm1 = nn.RMSNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, n_head, head_dim, rope)
        self.norm2 = nn.RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, ff_dim)

    def forward(self, x):
        # 正規化した入力をAttentionとSwiGLUに通し、残差接続で元の形状を保ちます。
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# GPTは、トークン埋め込み、複数のBlock、正規化、語彙次元への射影で構成されます。
class GPT(nn.Module):
    def __init__(self, vocab_size, max_context_len, embed_dim, n_head, n_layer, ff_dim, theta=10000):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_context_len = max_context_len
        self.embed_dim = embed_dim
        self.n_head = n_head
        self.n_layer = n_layer
        self.ff_dim = ff_dim
        self.theta = theta

        self.embed = nn.Embedding(vocab_size, embed_dim)

        head_dim = embed_dim // n_head
        rope = RoPE(theta, head_dim, max_context_len)

        self.blocks = nn.ModuleList([
            Block(embed_dim, n_head, ff_dim, rope)
            for _ in range(n_layer)
        ])

        self.norm = nn.RMSNorm(embed_dim)
        self.unembed = nn.Linear(embed_dim, vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids):
        # idsの形状は (バッチサイズ, トークン数) で、埋め込み後は (B, C, embed_dim) です。
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        # 語彙次元へ射影し、ロジットの形状は (B, C, vocab_size) になります。
        logits = self.unembed(x)
        return logits

    def save(self, file_path):
        # モデルの状態と構築用のハイパーパラメータを保存します。
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'vocab_size': self.vocab_size,
            'max_context_len': self.max_context_len,
            'embed_dim': self.embed_dim,
            'n_head': self.n_head,
            'n_layer': self.n_layer,
            'ff_dim': self.ff_dim,
            'theta': self.theta,
        }
        torch.save(checkpoint, file_path)

    @classmethod
    def load_from(cls, file_path, device='cpu'):
        # 保存されたハイパーパラメータでモデルを再構成し、状態を復元します。
        checkpoint = torch.load(file_path, map_location=device)

        model = cls(
            vocab_size=checkpoint['vocab_size'],
            max_context_len=checkpoint['max_context_len'],
            embed_dim=checkpoint['embed_dim'],
            n_head=checkpoint['n_head'],
            n_layer=checkpoint['n_layer'],
            ff_dim=checkpoint['ff_dim'],
            theta=checkpoint['theta']
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)

        return model


# 直接実行したときだけ、デモ用のモデルと入力を用意します。
if __name__ == "__main__":
    # ハイパーパラメータ
    vocab_size = 10000
    max_context_len = 256
    embed_dim = 384
    n_head = 6
    n_layer = 6
    ff_dim = int(embed_dim * 8 / 3)
    theta = 10000

    # モデルの初期化
    model = GPT(vocab_size, max_context_len, embed_dim, n_head,
                n_layer, ff_dim, theta)
    # 動作テスト
    batch_size = 8
    dummy_input = torch.randint(0, vocab_size, (batch_size, max_context_len))
    logits = model(dummy_input)
    print(logits.shape)  # torch.Size([8, 256, 10000])