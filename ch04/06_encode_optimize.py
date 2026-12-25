# マージ規則を使ってテキストをエンコード・デコードするBPEトークナイザです。
# 入力を特殊トークンと事前トークンに分け、優先度の高いIDペアを順にマージします。
# import時はファイルを読み込まず、スクリプト実行時だけデモを実行します。
import os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append('.')

from storybot.tokenizer import pretokenize, count_pairs, merge

import pickle
import regex as re
from tqdm import tqdm


# マージ規則からIDとバイト列の対応を作り、テキストのエンコードとデコードを行います。
class BPETokenizer:
    def __init__(self, merge_rules, end_token="<|endoftext|>"):
        self.merge_rules = merge_rules
        self.end_token = end_token
        # 256個のバイトIDの後にマージIDを割り当て、終了トークンIDを直後に配置します。
        self.end_token_id = 256 + len(merge_rules)

        # 0〜255のIDは、対応する1バイトの値を表します。
        self.id_to_bytes = {i: bytes([i]) for i in range(256)}
        # 各マージIDが表すバイト列を、2つの元IDのバイト列を連結して構築します。
        for (id1, id2), new_id in merge_rules.items():
            self.id_to_bytes[new_id] = self.id_to_bytes[id1] + self.id_to_bytes[id2]
        self.id_to_bytes[self.end_token_id] = self.end_token.encode("utf-8")

        self.vocab_size = len(self.id_to_bytes)

    # pickleファイルからマージ規則を読み込み、トークナイザを作成します。
    @staticmethod
    def load_from(filepath):
        with open(filepath, "rb") as f:
            merge_rules = pickle.load(f)
        return BPETokenizer(merge_rules)

    # UTF-8のバイトID列から、学習した優先度に従ってペアをマージします。
    def _encode_text(self, text):
        ids = list(text.encode("utf-8"))

        def get_merge_priority(pair):
            return self.merge_rules.get(pair, float('inf'))  # 存在しないペアは最低優先度

        while len(ids) > 1:
            # 現在のペアを取得（❶）
            counts = count_pairs(ids)

            # 最優先ペアを特定（❷）
            best_pair = min(counts, key=get_merge_priority)

            # マージ可能性の確認（❸）
            if best_pair not in self.merge_rules:
                break

            # マージの実行（❹）
            new_id = self.merge_rules[best_pair]
            ids = merge(ids, best_pair, new_id)

        return ids

    # 終了トークンを個別のIDに変換し、通常部分は事前トークンごとにエンコードします。
    def encode(self, input_text, show_progress=False):
        pattern = '(' + re.escape(self.end_token) + ')'
        texts = re.split(pattern, input_text)
        all_ids = []

        texts = tqdm(texts) if show_progress else texts

        for text in texts:
            if text == self.end_token:
                all_ids.append(self.end_token_id)
            else:
                for pretoken in pretokenize(text):
                    ids = self._encode_text(pretoken)
                    all_ids.extend(ids)

        return all_ids

    # 各IDのバイト列を連結し、UTF-8としてデコードします。
    def decode(self, ids):
        byte_list = [self.id_to_bytes[i] for i in ids]
        text_bytes = b"".join(byte_list)
        text = text_bytes.decode("utf-8", errors="replace")
        return text


# スクリプト実行時だけ、保存済みの規則でデモを実行します。
if __name__ == "__main__":
    tokenizer = BPETokenizer.load_from("codebot/merge_rules.pkl")

    file_path = "codebot/tiny_codes.txt"
    text = open(file_path).read()
    ids = tokenizer.encode(text, show_progress=True)
    print(len(ids))