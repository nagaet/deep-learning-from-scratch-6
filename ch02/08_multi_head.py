import torch
import torch.nn as nn
import torch.nn.functional as F

# ここのファイルでは、複数のAttentionヘッドを並列に計算し、結果を一つに戻します。
# どちらのデモも、スクリプトとして実行したときだけ行います。

if __name__ == "__main__":
    B = 2   # バッチサイズ（batch_size）
    C = 4   # コンテキスト長（context_len）
    E = 16  # 埋め込みの次元数（embed_dim）
    H = 3   # ヘッド数（n_head）
    D = 8   # ヘッドの次元数（head_dim）

    # 入力テンソル
    x = torch.randn(B, C, E)

    # 効率的な実装：全ヘッド分の重みを一つの行列にまとめる
    W_q = nn.Linear(E, H*D, bias=False)
    W_k = nn.Linear(E, H*D, bias=False)
    W_v = nn.Linear(E, H*D, bias=False)

    Q = W_q(x)  # (B, C, H*D)
    K = W_k(x)  # (B, C, H*D)
    V = W_v(x)  # (B, C, H*D)

    # 各ヘッドに分割して並べ替え
    Q = Q.view(B, C, H, D).transpose(1, 2)  # (B, H, C, D)
    K = K.view(B, C, H, D).transpose(1, 2)  # (B, H, C, D)
    V = V.view(B, C, H, D).transpose(1, 2)  # (B, H, C, D)

    scores = torch.matmul(Q, K.transpose(-2, -1))  # (B, H, C, C)
    # ヘッドの次元数 D の平方根で割ってスケーリングします。
    scores = scores / (D ** 0.5)

    # 因果マスクを適用し、未来の位置へのAttentionを禁止します。
    mask = torch.tril(torch.ones(C, C, device=scores.device))
    scores = scores.masked_fill(mask == 0, float('-inf'))

    # Attention重み
    weights = F.softmax(scores, dim=-1)  # (B, H, C, C)
    hidden = torch.matmul(weights, V)   # (B, H, C, D)

    # ヘッドの結合: (B, H, C, D) → (B, C, H*D)
    hidden = hidden.transpose(1, 2)  # (B, C, H, D)
    hidden = hidden.contiguous().view(B, C, H*D)  # (B, C, H*D)

    # 出力変換: (B, C, H*D) → (B, C, E)
    W_o = nn.Linear(H*D, E, bias=False)
    output = W_o(hidden)  # (B, C, E)


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, n_head, head_dim, dropout_rate=0.1):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        E, H, D = embed_dim, n_head, head_dim

        # 全ヘッド分のQ, K, Vと出力変換の行列です。
        self.W_q = nn.Linear(E, H*D, bias=False)
        self.W_k = nn.Linear(E, H*D, bias=False)
        self.W_v = nn.Linear(E, H*D, bias=False)
        self.W_o = nn.Linear(H*D, E, bias=False)

        # Dropoutを追加
        self.attention_dropout = nn.Dropout(dropout_rate)
        self.output_dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        B, C, E = x.shape  # バッチサイズ、コンテキスト長、埋め込み次元
        H, D = self.n_head, self.head_dim  # ヘッドサイズ、ヘッドの次元数

        # Q, K, V の計算
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 各ヘッドに分割して並べ替え: (B, C, H*D) → (B, H, C, D)
        Q = Q.view(B, C, H, D).transpose(1, 2)  # (B, H, C, D)
        K = K.view(B, C, H, D).transpose(1, 2)  # (B, H, C, D)
        V = V.view(B, C, H, D).transpose(1, 2)  # (B, H, C, D)

        scores = torch.matmul(Q, K.transpose(-2, -1))  # (B, H, C, C)
        # ヘッドの次元数 D の平方根で割ってスケーリングします。
        scores = scores / (D ** 0.5)

        # 因果マスクを適用し、未来の位置へのAttentionを禁止します。
        mask = torch.tril(torch.ones(C, C, device=scores.device))
        scores = scores.masked_fill(mask == 0, float('-inf'))

        # Attention重み
        weights = F.softmax(scores, dim=-1)  # (B, H, C, C)
        weights = self.attention_dropout(weights)  # weightsにDropout
        hidden = torch.matmul(weights, V)  # (B, H, C, D)

        # ヘッドの結合と出力変換
        hidden = hidden.transpose(1, 2).contiguous()  # (B, C, H, D)
        hidden = hidden.view(B, C, H * D)  # (B, C, H*D)
        output = self.W_o(hidden)  # (B, C, E)
        output = self.output_dropout(output)  # 最終出力にDropout

        return output


if __name__ == "__main__":
    # 使用例
    embed_dim = 512
    n_head = 8
    head_dim = 64

    mha = MultiHeadAttention(embed_dim, n_head, head_dim)

    # テスト用データ
    batch_size = 2
    context_len = 10
    x = torch.randn(batch_size, context_len, embed_dim)

    # 実行
    output = mha(x)
    print(f"入力形状: {x.shape}")       # (2, 10, 512)
    print(f"出力形状: {output.shape}") # (2, 10, 512)
