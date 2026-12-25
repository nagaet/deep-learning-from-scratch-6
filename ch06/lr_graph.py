# ウォームアップ付きのコサインアニーリングとD2Zの学習率曲線を描くファイルです。
# import時にはフォント設定、データ生成、描画、PNG保存を行いません。

import matplotlib.pyplot as plt
import numpy as np

# 日本語フォント設定
# 直接実行したときだけ、フォント設定とデータ生成を行います。
if __name__ == "__main__":
    plt.rcParams['font.family'] = 'Hiragino Sans'  # macOS
    # plt.rcParams['font.family'] = 'Yu Gothic'  # Windows

    # パラメータ
    warmup_ratio = 0.05  # ウォームアップ期間（全体の5%）
    eta_min_ratio = 0.1  # コサインアニーリングの最小学習率（最大の10%）

    # データ生成
    t = np.linspace(0, 1, 1000)

# tの各時点について、ウォームアップ後にコサイン関数で学習率を計算します。
# 戻り値lrはtと同じ形状のNumPy配列です。
def cosine_annealing(t, warmup_ratio, eta_min_ratio):
    lr = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti < warmup_ratio:
            # ウォームアップ: 0 -> 1
            lr[i] = ti / warmup_ratio
        else:
            # コサインアニーリング: 1 -> eta_min
            progress = (ti - warmup_ratio) / (1 - warmup_ratio)
            lr[i] = eta_min_ratio + 0.5 * (1 - eta_min_ratio) * (1 + np.cos(np.pi * progress))
    return lr

# tの各時点について、ウォームアップ後に線形関数で学習率を計算します。
# 戻り値lrはtと同じ形状のNumPy配列です。
def d2z(t, warmup_ratio):
    lr = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti < warmup_ratio:
            # ウォームアップ: 0 -> 1
            lr[i] = ti / warmup_ratio
        else:
            # 線形減衰: 1 -> 0
            progress = (ti - warmup_ratio) / (1 - warmup_ratio)
            lr[i] = 1 - progress
    return lr

# 直接実行したときだけ、曲線を計算してプロットとPNG保存を行います。
if __name__ == "__main__":
    cosine_lr = cosine_annealing(t, warmup_ratio, eta_min_ratio)
    d2z_lr = d2z(t, warmup_ratio)

    # プロット作成
    fig, ax = plt.subplots(figsize=(10, 6))

    # ウォームアップ領域をグレーで塗りつぶし
    ax.axvspan(0, warmup_ratio, color='lightgray', alpha=0.5)
    ax.text(0.01, 1.02, 'ウォームアップ', fontsize=10, va='bottom')

    # 学習率曲線
    ax.plot(t, cosine_lr, 'b-', linewidth=2, label='コサインアニーリング')
    ax.plot(t, d2z_lr, color='orange', linestyle='--', linewidth=2, label='D2Z')

    # 軸の設定
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('学習の進行度', fontsize=12)
    ax.set_ylabel('学習率', fontsize=12)

    # グリッド
    ax.grid(True, linestyle='--', alpha=0.7)

    # 凡例
    ax.legend(loc='upper right', fontsize=12)

    # 余白調整
    plt.tight_layout()

    # PNGで保存
    plt.savefig('lr_schedule.png', format='png', bbox_inches='tight')
    plt.close()