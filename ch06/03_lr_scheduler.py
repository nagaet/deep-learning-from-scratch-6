# 学習率のウォームアップと線形アニーリングを計算するファイルです。
# import時には処理を実行せず、get_lrを呼び出すだけの安全なモジュールです。


# 学習率はスカラーで、ウォームアップ後に最大値から0へ線形に減少します。
def get_lr(it, max_lr, warmup_iters, max_iters):
    # ウォームアップ：0 -> max_lr
    if it < warmup_iters:
        return max_lr * (it / warmup_iters)

    # アニーリング：max_lr -> 0
    if it < max_iters:
        progress = (it - warmup_iters) / (max_iters - warmup_iters)
        return max_lr * (1.0 - progress)

    return 0.0