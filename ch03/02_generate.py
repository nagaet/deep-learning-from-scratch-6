# このファイルでは、学習済みモデルを使ってプロンプトからテキストを生成します。
import os
import sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append('.')

import torch
import torch.nn.functional as F
from codebot.model import GPT
from codebot.tokenizer import BPETokenizer
from codebot.utils import get_device


# 設定
device = get_device()
model_path = 'codebot/model_pretrain.pt'
tokenizer_path = 'codebot/merge_rules.pkl'

# 生成設定
prompt = "def"  # 生成の開始プロンプト
max_new_tokens = 200  # 生成するトークン数の上限
temperature = 1.0  # 温度パラメータ（高いほどランダム）

@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=1000, temperature=1.0):
    # 生成時はDropoutなどを無効にする評価モードに切り替えます。
    model.eval()  # 評価モード

    # プロンプトをトークン化
    device = next(model.parameters()).device  # パラメータのデバイスを取得
    # 文字列をトークンID列に変換し、バッチ次元を付けて形状 (1, prompt_length) にします。
    ids = tokenizer.encode(prompt)
    ids = torch.tensor([ids], dtype=torch.long, device=device)

    # 生成されたトークンを保持する変数
    generated_ids = ids.clone()

    # トークン生成ループ
    for _ in range(max_new_tokens):
        # コンテキスト長を超えた場合、古いトークンを切り捨てる
        # idsは形状 (1, sequence_length) で、超過時は末尾のmax_context_len個のトークンに切り詰めます。
        if ids.size(1) > model.max_context_len:
            ids = ids[:, -model.max_context_len:]

        # 最後の位置のロジットを取得（次トークンの予測）
        # model(ids)から最後の位置だけを取り出し、形状 (batch_size, vocab_size) のlogitsにします。
        logits = model(ids)[:, -1, :]
        # temperature == 0ではargmaxで確定的に次トークンを選びます。
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            # temperature > 0ではsoftmaxで確率分布を作り、multinomialでサンプリングします。
            probs = F.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        # 終了トークンが生成されたら停止
        # 生成IDがtokenizer.end_token_idなら、これ以上生成せずにループを抜けます。
        if next_id.item() == tokenizer.end_token_id:
            break

        # 生成したトークンを追加
        ids = torch.cat((ids, next_id), dim=1)
        generated_ids = torch.cat((generated_ids, next_id), dim=1)

    # デコードして返す
    # プロンプトを含む生成ID列を文字列に変換して返します。
    generated_text = tokenizer.decode(generated_ids[0].tolist())
    return generated_text

if __name__ == "__main__":
    # トークナイザとモデルを読み込み
    tokenizer = BPETokenizer.load_from(tokenizer_path)
    model = GPT.load_from(model_path, device=device)

    # テキスト生成
    for i in range(5):
        print(f"--- サンプル {i+1} ---")
        generated_text = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )
        print(generated_text)
        print()