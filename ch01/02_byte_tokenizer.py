# このファイルでは、UTF-8で文字をバイト列に変換し、バイト値をトークンIDとして使う
# ByteTokenizerのエンコードとデコードの仕組みを確認します。
if __name__ == "__main__":
    # 'A' の場合
    encoded = 'A'.encode("utf-8")
    print(encoded)        # b'A'
    print(list(encoded))  # [65]

    # 'あ' の場合
    encoded = 'あ'.encode("utf-8")
    print(encoded)        # b'\xe3\x81\x82'
    print(list(encoded))  # [227, 129, 130]

    ids = [65]
    decoded = bytes(ids).decode("utf-8")
    print(decoded)   # 'A'


class ByteTokenizer:
    # UTF-8のバイト列を0～255のID列に変換します。
    def encode(self, text):
        return list(text.encode("utf-8"))

    # ID列をバイト列に戻してUTF-8でデコードします。
    def decode(self, ids):
        return bytes(ids).decode("utf-8")


if __name__ == "__main__":
    # 使用例
    tokenizer = ByteTokenizer()
    text = "hello世界😁"

    # エンコード
    ids = tokenizer.encode(text)
    print(ids)  # [104, 101, 108, 108, 111, 228, 184, 150, 231, 149, 140, 240, 159, 152, 129]

    # デコード
    decoded = tokenizer.decode(ids)
    print(decoded)  # hello世界😁
