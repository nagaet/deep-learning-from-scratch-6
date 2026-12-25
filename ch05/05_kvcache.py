# このファイルでは、Transformerによるテキスト生成を
# 「KV-Cacheを使わない方法」と「KV-Cacheを使う方法」で試し、実行時間を比較します。
# まず各クラスの役割を読み、最後のgenerate_without_cacheとgenerate_with_cacheを比較すると全体像がつかめます。

import torch
import torch.nn as nn
import torch.nn.functional as F
import time


class RoPE(nn.Module):
    # RoPEは、トークンの「位置」に応じてQとKの値を回転させる処理です。
    # 同じ単語でも、文の中で前か後ろかによって位置の情報が加わります。
    def __init__(self, theta, key_dim, max_context_len):
        super().__init__()
        # RoPEでは隣り合う2次元を1組として回転させるため、key_dimは偶数である必要があります。
        assert key_dim % 2 == 0
        half = key_dim // 2

        # RoPEで使う各次元ごとの周波数を計算します。
        # thetaを底として、次元が増えるほど周波数が小さくなります。
        half_ids = torch.arange(0, half)
        inv_freq = 1.0 / (theta ** ( (2.0 * half_ids) / key_dim ))  # (half,)

        # 0からmax_context_len-1までのトークン位置を用意します。
        positions = torch.arange(max_context_len)  # (max_context_len,)
        # 各位置と各次元の周波数を掛けて、回転角度を求めます。
        angles = positions[:, None] * inv_freq[None, :]  # (max_context_len, half)

        # 回転に必要なcosとsinを、あらかじめ全位置分計算して保存します。
        cos = torch.cos(angles)  # (max_context_len, half)
        sin = torch.sin(angles)  # (max_context_len, half)

        # register_bufferを使うと、モデルのデバイス移動にもcosとsinが追従します。
        self.register_buffer("cos_cache", cos)
        self.register_buffer("sin_cache", sin)

    def forward(self, x, offset=0):
        # xの形状は (バッチサイズ, ヘッド数, トークン数, 1ヘッドあたりの次元数) です。
        batch_size, num_head, context_len, key_dim = x.shape

        # float32（単精度浮動小数点）で計算し、最後に入力時のdtypeに戻します。
        input_dtype = x.dtype
        x = x.float()

        # offsetを考慮して位置エンコーディングを取得
        # KV-Cacheを使う場合は、現在処理しているトークンの位置offsetからcosとsinを取り出します。
        max_context_len = self.cos_cache.size(0)
        if offset + context_len > max_context_len:
            # 位置がキャッシュの範囲を超える場合は、使用可能な最後の位置になるようoffsetを調整します。
            offset = max_context_len - context_len

        cos = self.cos_cache[offset:offset + context_len]
        sin = self.sin_cache[offset:offset + context_len]

        # 0番目、2番目、...の次元をx_even、1番目、3番目、...の次元をx_oddに分けます。
        x_even = x[..., 0::2]
        x_odd  = x[..., 1::2]

        # (x_even, x_odd) を2次元のベクトルとみなし、角度に応じて回転させます。
        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd  = x_even * sin + x_odd * cos

        # 2つの成分を最後の次元に積み重ね、元の key_dim 次元の形状に戻します。
        out = torch.stack([x_rot_even, x_rot_odd], dim=-1)
        out = out.reshape(batch_size, num_head, context_len, key_dim)

        return out.to(input_dtype)


class MultiHeadAttention(nn.Module):
    # MultiHeadAttentionは、複数のヘッドで並行にAttentionを計算する層です。
    def __init__(self, embed_dim, n_head, head_dim, rope=None):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        # E: 埋め込み次元, H: ヘッド数, D: 1ヘッドあたりの次元数
        E, H, D = embed_dim, n_head, head_dim

        # 入力のE次元をH*D次元に写し、ヘッドごとにD次元のQ/K/Vを作ります。
        # W_oは、各ヘッドの計算結果を元のE次元に戻すための線形層です。
        self.W_q = nn.Linear(E, H*D, bias=False)
        self.W_k = nn.Linear(E, H*D, bias=False)
        self.W_v = nn.Linear(E, H*D, bias=False)
        self.W_o = nn.Linear(H*D, E, bias=False)

        self.rope = rope

        # KV-Cacheは、過去のトークンのKeyとValueを保存して再利用するための仕組みです。
        # 初めて保存するときはNone、以降はテンソルを保持します。
        self.k_cache = None  # Keyのキャッシュ
        self.v_cache = None  # Valueのキャッシュ
        # 今回入力するトークンの位置を表し、RoPEで使われます。
        self.cache_offset = 0  # 現在のキャッシュ位置を追跡

    def forward(self, x, use_cache=False):
        # xの形状は (バッチサイズB, 入力トークン数C, 埋め込み次元E) です。
        B, C, E = x.shape
        H, D = self.n_head, self.head_dim

        # 各トークンの埋め込みを、Q（Query）、K（Key）、V（Value）に変換します。
        # Queryは「何を探すか」、Keyは「何を持っているか」、Valueは「取り出す情報」です。
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # (B, C, H*D) を (B, H, C, D) に変形し、トークン軸とヘッド軸を入れ替えます。
        Q = Q.view(B, C, H, D).transpose(1, 2)
        K = K.view(B, C, H, D).transpose(1, 2)
        V = V.view(B, C, H, D).transpose(1, 2)

        # RoPEにoffsetを渡す
        # QとKだけに位置情報を付けます。Vには付けません。
        # use_cache=Trueのときは、cache_offsetを渡して新しいトークンの位置を指定します。
        if self.rope is not None:
            if use_cache:
                Q = self.rope(Q, self.cache_offset)
                K = self.rope(K, self.cache_offset)
            else:
                Q = self.rope(Q)
                K = self.rope(K)

        # KV-Cacheの処理
        if use_cache:
            # Prefill（初回）かDecode（2回目以降）かを判定
            # k_cacheがNoneなら初回（Prefill）、そうでなければ次のトークン（Decode）です。
            is_first_call = (self.k_cache is None)

            if is_first_call:
                # Prefill: 開始トークン列に対するK/Vをそのままキャッシュに保存します。
                self.k_cache = K
                self.v_cache = V
            else:
                # Decode: 新しい1トークンのK/Vを、既存のキャッシュの後ろに連結します。
                # dim=2はトークン軸なので、過去のトークンの後に新しいトークンを追加します。
                self.k_cache = torch.cat([self.k_cache, K], dim=2)
                self.v_cache = torch.cat([self.v_cache, V], dim=2)

            # 今回処理したトークン数Cだけ、次の位置へのオフセットを進めます。
            self.cache_offset += C

            # キャッシュ使用時は、入力したトークンのQと、キャッシュ全体のK/Vを使います。
            K = self.k_cache
            V = self.v_cache

        # QとKの内積を取り、各クエリが各キーにどれだけ注意を向けるかを表すscoresを計算します。
        # scoresの形状は (B, H, 現在のクエリ数, Kのトークン数) です。
        scores = torch.matmul(Q, K.transpose(-2, -1))
        # 次元数Dの平方根で割ることで、scoresが大きくなりすぎるのを防ぎます。
        scores = scores / (D ** 0.5)

        # Causal Mask（KVキャッシュ使用時は不要）
        # 通常の計算やPrefillでは、未来のトークンを見ないようにCausal Maskを適用します。
        # Decodeでは現在のトークンがキャッシュの最後にあるため、マスクは不要です。
        if not use_cache or is_first_call:
            mask = torch.tril(torch.ones(C, C, device=scores.device))
            # maskが0の位置（未来）を -inf にして、softmax後に確率0にします。
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # scoresを確率に変換し、重み付き和で各トークンの情報を混ぜ合わせます。
        weights = F.softmax(scores, dim=-1)
        hidden = torch.matmul(weights, V)

        # ヘッドごとの結果を元に戻し、最後にW_oで埋め込み次元に射影します。
        hidden = hidden.transpose(1, 2).contiguous()
        hidden = hidden.view(B, C, H * D)
        output = self.W_o(hidden)
        return output

    def clear_cache(self):
        """キャッシュをクリアする"""
        # 次の生成に備えて、保存したK/Vと位置オフセットを初期状態に戻します。
        self.k_cache = None
        self.v_cache = None
        self.cache_offset = 0

def silu(x):
    # SiLUは x * sigmoid(x) で計算されます。
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    # SwiGLUは、2つの線形変換をSiLUでゲートしたFFN（Feed Forward Network）です。
    def __init__(self, x_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            # hidden_dimを省略した場合は、埋め込み次元の8/3倍を隠れ次元にします。
            hidden_dim = int(x_dim * 8 / 3)

        # WとVから同じ大きさのaとbを作ります。
        self.W = nn.Linear(x_dim, hidden_dim, bias=False)
        self.V = nn.Linear(x_dim, hidden_dim, bias=False)
        # Oで隠れ次元から元の埋め込み次元に戻します。
        self.O = nn.Linear(hidden_dim, x_dim, bias=False)

    def forward(self, x):
        a = self.W(x)
        b = self.V(x)

        # SiLU(a)とbを要素ごとに掛けて、情報を通すかどうかを制御します。
        gated = F.silu(a) * b  # silu(a) * b
        out = self.O(gated)
        return out

class Block(nn.Module):
    # 1つのTransformerブロックです。AttentionとFFNの前にRMSNormを置き、残差接続で入力を足し戻します。
    def __init__(self, embed_dim, n_head, ff_dim, rope=None):
        super().__init__()
        # 全体の埋め込み次元をヘッド数で分け、1ヘッドあたりの次元数を求めます。
        head_dim = embed_dim // n_head
        self.norm1 = nn.RMSNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, n_head, head_dim, rope)
        self.norm2 = nn.RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, ff_dim)

    def forward(self, x, use_cache=False):
        # 正規化した入力をAttentionに渡し、結果を入力に残差として足します。
        x = x + self.attn(self.norm1(x), use_cache=use_cache)
        # 次にFFNを適用し、もう一度残差接続で足します。
        x = x + self.ffn(self.norm2(x))
        return x

    def clear_cache(self):
        """キャッシュをクリアする"""
        # このブロック内のAttentionのキャッシュだけをクリアします。
        self.attn.clear_cache()


class GPT(nn.Module):
    # vocab_size: 語彙数, max_context_len: 扱える最大トークン数
    # embed_dim: 埋め込み次元, n_head: ヘッド数, n_layer: ブロック数, ff_dim: FFNの隠れ次元
    def __init__(self, vocab_size, max_context_len, embed_dim, n_head, n_layer, ff_dim, theta=10000):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_context_len = max_context_len
        self.embed_dim = embed_dim
        self.n_head = n_head
        self.n_layer = n_layer
        self.ff_dim = ff_dim
        self.theta = theta

        # トークンIDを、固定長の埋め込みベクトルに変換します。
        self.embed = nn.Embedding(vocab_size, embed_dim)

        # 全てのブロックで共通のRoPEを使い、1ヘッドあたりの次元数を指定します。
        head_dim = embed_dim // n_head
        rope = RoPE(theta, head_dim, max_context_len)

        # 同じ構成のTransformerブロックをn_layer個並べます。
        self.blocks = nn.ModuleList([
            Block(embed_dim, n_head, ff_dim, rope)
            for _ in range(n_layer)
        ])

        # 最後にRMSNormで整え、各語彙のスコア（logits）へ変換します。
        self.norm = nn.RMSNorm(embed_dim)
        self.unembed = nn.Linear(embed_dim, vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        # 線形層と埋め込み層の重みを、平均0・標準偏差0.02の正規分布で初期化します。
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            # バイアスがある層は0で初期化します。
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids, use_cache=False):
        # idsの形状は (バッチサイズ, トークン数) です。
        # 埋め込み → 各ブロック → 正規化 → 語彙ごとのlogits、という流れです。
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x, use_cache=use_cache)
        x = self.norm(x)
        logits = self.unembed(x)
        return logits

    def save(self, file_path):
        # モデルの重みと、再構築に必要な設定をまとめてファイルに保存します。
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
        # 保存した設定から同じ構成のモデルを作り、保存した重みを読み込みます。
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

        # 保存した重みをモデルに読み込み、指定したデバイスへ移動します。
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)

        return model

    def clear_cache(self):
        """全てのブロックのキャッシュをクリアする"""
        # 全ブロックのKV-Cacheをクリアします。
        for block in self.blocks:
            block.clear_cache()


def generate_without_cache(model, start_ids, max_new_tokens):
    # KV-Cacheを使わない生成では、毎回、開始トークンから現在までの全トークンを入力します。
    # 戻り値には、開始トークンと生成したトークンの両方が含まれます。
    model.eval()

    ids = start_ids  # 最初のトークン
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # 全トークンを入力してモデルを実行し、最後の位置のlogitsから次のトークンを選びます。
            logits = model(ids, use_cache=False)
            # logitsが最も高い語彙IDを次のトークンとして選びます（argmax）。
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            # 生成したトークンをidsの末尾に追加します。
            ids = torch.cat([ids, next_id], dim=1)

    return ids

def generate_with_cache(model, start_ids, max_new_tokens):
    # KV-Cacheを使うと、初回は開始トークン列を処理し、2回目以降は新しい1トークンだけを処理します。
    # 過去のK/Vを使い回すため、毎回全トークンを計算し直す必要がありません。
    # idsは出力用の全トークンを保持し、next_idは次の入力用に更新します。
    model.eval()

    ids = start_ids  # 最初のトークン
    next_id = start_ids
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # 前回選んだ1トークン（初回はstart_ids）をmodelに渡します。
            logits = model(next_id, use_cache=True)
            # logitsが最も高い語彙IDを次のトークンとして選びます。
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            ids = torch.cat([ids, next_id], dim=1)
    return ids

def measure_generation_time(model, start_ids, use_cache, num_tokens=200):
    # キャッシュの有無で生成時間を測り、同じモデル・開始トークンで比較します。
    if not use_cache:
        # キャッシュを使わない場合は、念のため以前のキャッシュをクリアします。
        model.clear_cache()

    # 生成処理だけの経過時間を秒単位で測定します。
    start_time = time.time()

    # use_cacheの値に応じて、対応する生成関数を呼び出します。
    if use_cache:
        generate_with_cache(model, start_ids, num_tokens)
    else:
        generate_without_cache(model, start_ids, num_tokens)

    # 開始時刻との差を経過時間として返します。
    elapsed = time.time() - start_time
    return elapsed

if __name__ == "__main__":
    # テスト用の小さなモデルで、200トークン生成の速度を比較します。
    model = GPT(vocab_size=1000, max_context_len=256, embed_dim=384,
                n_head=6, n_layer=6, ff_dim=1024)


    # 開始トークンのIDを42に固定します。
    start_ids = torch.tensor([[42]])  # 開始トークンID

    # 同じ開始トークンから生成し、KV-Cacheの有無で経過時間を比較します。
    time_without = measure_generation_time(model, start_ids, use_cache=False)
    time_with = measure_generation_time(model, start_ids, use_cache=True)
    # 経過時間と、KV-Cacheなしの時間をありの時間で割った高速化率を表示します。
    print(f"KV-Cacheなし: {time_without:.2f}秒")
    print(f"KV-Cacheあり: {time_with:.2f}秒")
    print(f"高速化率: {time_without / time_with:.1f}倍")

# 以下は、2つの生成方法が同じトークン列を返すかを確認するための参考コードです。
"""
print("\n=== 出力の一致確認 ===")
model.clear_cache()

# 同じ開始トークンで生成

# KV-Cacheなしで生成
output_without = generate_without_cache(model, start_ids, max_new_tokens=max_new_tokens)
print(f"KV-Cacheなし: {output_without[0, :11].tolist()}")

# KV-Cacheありで生成
model.clear_cache()
output_with = generate_with_cache(model, start_ids, max_new_tokens=max_new_tokens)

print(f"KV-Cacheあり: {output_with[0, :11].tolist()}")

print(output_with.shape, output_without.shape)
# 一致確認
if torch.equal(output_without[:, :max_new_tokens], output_with[:, :max_new_tokens]):
    print("✓ 出力が一致しました!")
else:
    print("✗ 出力が一致しません")
    print(f"差分の数: {(output_without[:, :max_new_tokens] != output_with[:, :max_new_tokens]).sum().item()}")
"""
