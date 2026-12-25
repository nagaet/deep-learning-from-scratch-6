import numpy as np

# このファイルでは、映画の特徴量と評価点を使い、類似度から新しい映画の評価を予測します。
# デモ用のデータと実行は、スクリプトとして実行したときだけ行います。

if __name__ == "__main__":
    # ディクショナリの例
    d = {
        'apple': 100,
        'banana': 200,
        'cherry': 300,
        'durian': 400
    }

    # キーを指定して値を取得
    query = 'banana'
    print(d[query])  # 200


    # キー: (アクション性, ドラマ性, コメディ性) 各0〜10で表現
    # バリュー: ユーザーの評価点 (0〜100点)
    movie_preferences = {
        (8, 2, 3): 85,  # アクション重視の映画
        (3, 9, 1): 70,  # ドラマ重視の映画
        (1, 2, 9): 60,  # コメディ重視の映画
        (5, 5, 5): 75,  # バランスの取れた映画
        (7, 6, 2): 80,  # アクションドラマ
        (2, 7, 6): 65,  # コメディドラマ
        (9, 1, 1): 90,  # 純粋なアクション
    }

    # 新しい映画
    new_movie = (6, 4, 5)


def soft_dictionary(query, dictionary):
    # クエリと各キーの内積を類似度として計算します。
    similarity = []
    for key in dictionary:
        s = np.dot(query, key)
        similarity.append(s)

    # ソフトマックスで、類似度を0〜1の重みに変換します。
    exp_similarity = np.exp(similarity)
    weights = exp_similarity / np.sum(exp_similarity)

    # 各重みと評価点を掛け合わせて合計します。
    result = 0
    for weight, value in zip(weights, dictionary.values()):
        result += weight * value

    return result, weights


if __name__ == "__main__":
    predicted_rating, weights = soft_dictionary(new_movie, movie_preferences)

    print(f"新しい映画 {new_movie} の予測評価: {predicted_rating:.2f} 点")
    print("\n各映画の重み:")
    for key, weight in zip(movie_preferences.keys(), weights):
        print(f"映画 {key}: {weight*100:.2f}%")
