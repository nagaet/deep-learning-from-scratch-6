from collections import defaultdict

# このファイルでは、BPEのマージルールを使ってテキストをトークンIDに変換し、元のテキストに戻します。
# count_pairs、merge、BPETokenizerの役割を確認します。

def count_pairs(ids):
    # 隣接する2つのIDをペアにして、出現回数を集計します。
    counts = defaultdict(int)
    for pair in zip(ids, ids[1:]):
        counts[pair] += 1
    return counts


def merge(ids, pair, new_id):
    # 指定したペアを新しいIDに置き換えたID列を作ります。
    merged_ids = []
    i = 0

    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i+1]) == pair:
            merged_ids.append(new_id)
            i += 2
        else:
            merged_ids.append(ids[i])
            i += 1

    return merged_ids


class BPETokenizer:
    # マージルールから、各IDが表すバイト列を復元します。
    def __init__(self, merge_rules):
        self.merge_rules = merge_rules

        # IDからバイト列への対応表（0~255を登録）
        self.id_to_bytes = {i: bytes([i]) for i in range(256)}

        # マージされたトークンは元のトークンのバイト列を連結
        for (id1, id2), new_id in merge_rules.items():
            self.id_to_bytes[new_id] = self.id_to_bytes[id1] + self.id_to_bytes[id2]

        # 語彙サイズを設定
        self.vocab_size = len(self.id_to_bytes)

    # テキストをUTF-8のバイトIDに変換してからマージします。
    def encode(self, text):
        ids = list(text.encode("utf-8"))

        # 学習時の順序でマージルールを適用
        for merge_pair, new_id in self.merge_rules.items():
            ids = merge(ids, merge_pair, new_id)

        return ids

    # 各トークンIDをバイト列に変換して連結し、UTF-8としてデコードします。
    def decode(self, ids):
        # 各トークンIDを対応するバイト列に変換
        byte_list = [self.id_to_bytes[i] for i in ids]

        # すべてのバイト列を連結
        combined_bytes = b"".join(byte_list)

        # バイト列をUTF-8テキストに変換
        text = combined_bytes.decode("utf-8", errors="replace")
        return text


if __name__ == "__main__":
    # 学習済みのマージルール
    merge_rules = {(105, 115): 256, (256, 32): 257, (105, 110): 258, (72, 101): 259}

    # トークナイザーを作成
    tokenizer = BPETokenizer(merge_rules)

    # テキストをエンコード
    text = "Hello世界😁"
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print(ids)  # [259, 108, 108, 111, 228, 184, 150, 231, 149, 140, 240, 159, 152, 129]
    print(decoded)  # Hello世界😁
