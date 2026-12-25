# TransformerベースのGPTモデルを定義するファイルです。
# トークンIDを埋め込み、RoPE付きの注意とSwiGLUフィードフォワードで処理し、語彙サイズ分のロジットを返します。
# import時にはデモ用のモデルを構築せず、クラス定義だけを行います。
import torch
import torch.nn as nn
import torch.nn.functional as F


# 回転位置埋め込み（RoPE）を計算する層です。
# 入力は (B, H, C, D) で、位置に応じた角度を使って最後のD次元を回転させます。
class RoPE(nn.Module):
    def __init__(self, theta, key_dim, max_context_len):
        super().__init__()
        assert key_dim % 2 == 0
        half = key_dim // 2

        # 周波数と位置から回転角度を計算し、cos/sinを (max_context_len, half) で保持します。
        half_ids = torch.arange(0, half)
        inv_freq = 1.0 / (theta ** ( (2.0 * half_ids) / key_dim ))  # (half,)

        positions = torch.arange(max_context_len)  # (max_context_len,)
        angles = positions[:, None] * inv_freq[None, :]  # (max_context_len, half)

        cos = torch.cos(angles)  # (max_context_len, half)
        sin = torch.sin(angles)  # (max_context_len, half)

        self.register_buffer("cos_cache", cos)
        self.register_buffer("sin_cache", sin)

    def forward(self, x, offset=0):
        # offsetを加えた位置のcos/sinを使い、入力 (B, H, C, D) の各位置を回転させます。
        batch_size, num_head, context_len, key_dim = x.shape

        # 入力の型を保存し、float32で計算
        input_dtype = x.dtype
        x = x.float()

        # offsetを考慮して位置エンコーディングを取得
        max_context_len = self.cos_cache.size(0)
        if offset + context_len > max_context_len:
            offset = max_context_len - context_len

        cos = self.cos_cache[offset:offset + context_len]
        sin = self.sin_cache[offset:offset + context_len]

        x_even = x[..., 0::2]
        x_odd  = x[..., 1::2]

        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd  = x_even * sin + x_odd * cos

        out = torch.stack([x_rot_even, x_rot_odd], dim=-1)
        out = out.reshape(batch_size, num_head, context_len, key_dim)

        return out.to(input_dtype)  # 元の型に戻す

# 複数ヘッドの因果自己注意を行う層です。
# KV-Cacheを使うと、過去のKeyとValueを保持したまま次のトークンを生成できます。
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

        # KV-Cache用の変数を追加
        self.k_cache = None  # Keyのキャッシュ
        self.v_cache = None  # Valueのキャッシュ
        self.cache_offset = 0  # 現在のキャッシュ位置を追跡

    def forward(self, x, use_cache=False):
        # 入力は (B, C, E)。Q/K/Vを (B, H, C, D) に整形して注意を計算します。
        B, C, E = x.shape
        H, D = self.n_head, self.head_dim

        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        Q = Q.view(B, C, H, D).transpose(1, 2)
        K = K.view(B, C, H, D).transpose(1, 2)
        V = V.view(B, C, H, D).transpose(1, 2)

        # RoPEにoffsetを渡す
        if self.rope is not None:
            if use_cache:
                Q = self.rope(Q, self.cache_offset)
                K = self.rope(K, self.cache_offset)
            else:
                Q = self.rope(Q)
                K = self.rope(K)

        # KV-Cacheの処理
        # 初回はK/Vを保存し、2回目以降は系列次元（dim=2）に新しいK/Vを連結します。
        # cache_offsetは次のトークンの位置を表し、clear_cacheでキャッシュと位置を初期化します。
        if use_cache:
            # Prefill（初回）かDecode（2回目以降）かを判定
            is_first_call = (self.k_cache is None)

            if is_first_call:
                # 初回:キャッシュを初期化
                self.k_cache = K
                self.v_cache = V
            else:
                # 2回目以降:新しいKeyとValueをキャッシュに追加
                self.k_cache = torch.cat([self.k_cache, K], dim=2)
                self.v_cache = torch.cat([self.v_cache, V], dim=2)

            # オフセットを更新(次のトークンの位置へ)
            self.cache_offset += C

            # キャッシュされた全てのKeyとValueを使用
            K = self.k_cache
            V = self.v_cache

        # 通常のAttention計算
        # QとKの内積から注意スコアを (B, H, C, K) で計算し、Dの平方根で割ってスケールをそろえます。
        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / (D ** 0.5)

        # Causal Maskの適用
        # - 学習時（use_cache=False）: 常に適用
        # - Prefill（初回・プロンプト全体処理）: 適用（各トークンは前方のみ）
        # - Decode（2回目以降・1トークン生成）: 不要（新トークンは全キャッシュにattend）
        if not use_cache or (use_cache and is_first_call):
            mask = torch.tril(torch.ones(C, C, device=scores.device))
            scores = scores.masked_fill(mask == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        hidden = torch.matmul(weights, V)  # (B, H, C, D)

        # 各ヘッドの出力を結合し、出力は (B, C, E) に戻します。
        hidden = hidden.transpose(1, 2).contiguous()
        hidden = hidden.view(B, C, H * D)
        output = self.W_o(hidden)
        return output

    def clear_cache(self):
        """キャッシュをクリアする"""
        self.k_cache = None
        self.v_cache = None
        self.cache_offset = 0

def silu(x):
    return x * torch.sigmoid(x)

# SwiGLUフィードフォワード層です。
# 入力 (B, C, x_dim) を隠れ次元に射影し、SiLU(a) * b を計算して x_dim 次元に戻します。
class SwiGLU(nn.Module):
    def __init__(self, x_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(x_dim * 8 / 3)

        self.W = nn.Linear(x_dim, hidden_dim, bias=False)
        self.V = nn.Linear(x_dim, hidden_dim, bias=False)
        self.O = nn.Linear(hidden_dim, x_dim, bias=False)

    def forward(self, x):
        # a/b/gatedは (B, C, hidden_dim) のテンソルです。
        a = self.W(x)
        b = self.V(x)

        gated = F.silu(a) * b  # silu(a) * b
        out = self.O(gated)
        return out

# 自己注意とSwiGLUを残差接続で組み合わせたTransformerブロックです。
class Block(nn.Module):
    def __init__(self, embed_dim, n_head, ff_dim, rope=None):
        super().__init__()
        head_dim = embed_dim // n_head
        self.norm1 = nn.RMSNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, n_head, head_dim, rope)
        self.norm2 = nn.RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, ff_dim)

    def forward(self, x, use_cache=False):
        # 入出力は (B, C, E)。RMSNorm、注意、SwiGLU、残差接続の順に処理します。
        x = x + self.attn(self.norm1(x), use_cache=use_cache)
        x = x + self.ffn(self.norm2(x))
        return x

    def clear_cache(self):
        """キャッシュをクリアする"""
        self.attn.clear_cache()


# トークン埋め込みからロジットまでを構成するGPTモデルです。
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

    def forward(self, ids, use_cache=False):
        # idsは (B, C)、埋め込み後に (B, C, E)。各Blockを通過し、出力は (B, C, vocab_size) です。
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x, use_cache=use_cache)
        x = self.norm(x)
        logits = self.unembed(x)
        return logits

    def save(self, file_path):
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

    def clear_cache(self):
        # 各BlockのAttentionキャッシュと位置情報を初期化します。
        for block in self.blocks:
            block.clear_cache()

if __name__ == "__main__":
    vocab_size = 1000
    max_context_len = 256
    embed_dim = 384
    n_head = 6
    n_layer = 6
    ff_dim = int(embed_dim * 8 / 3)
    theta = 10000

    # モデルを作成
    model = GPT(vocab_size, max_context_len, embed_dim, n_head,
                n_layer, ff_dim, theta)
    # 動作テスト
    dummy_input = torch.randint(0, vocab_size, (1, max_context_len))
    logits = model(dummy_input)
    print(f"出力形状: {logits.shape}")