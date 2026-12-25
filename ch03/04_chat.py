# このファイルでは、ユーザーの入力をプロンプトに整形し、学習済みモデルで応答を生成します。
import os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append('.')

from codebot.model import GPT
from codebot.tokenizer import BPETokenizer
from codebot.utils import generate, get_device

# 設定
device = get_device()
#model_path = 'codebot/model_sft.pt'
model_path = 'codebot/model_grpo.pt'
tokenizer_path = 'codebot/merge_rules.pkl'
max_new_tokens = 200
temperature = 1.0

# ユーザーの発話をInstructionとResponseの形式に埋め込み、モデルへの入力を作ります。
def format_prompt(user_message):
    return f"### Instruction:\n{user_message}\n\n### Response:\n"

if __name__ == "__main__":
    # モデルとトークナイザの読み込み
    tokenizer = BPETokenizer.load_from(tokenizer_path)
    model = GPT.load_from(model_path, device=device)

    while True:
        # ユーザーから入力を受け取り、空の入力はスキップします。
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        # プロンプトのフォーマットと生成
        # format_promptで入力をプロンプトに整形し、generateで応答を生成します。
        prompt = format_prompt(user_input)
        response = generate(model, tokenizer, prompt, max_new_tokens, temperature)

        # アシスタントの応答部分のみ抽出
        # Response以降だけを取り出して、余分な空白を除きます。
        if "### Response:" in response:
            response = response.split("### Response:")[-1].strip()

        # 改行が含まれているかで出力形式を切り替える
        # 応答を改行の有無に応じて整形して表示します。
        if "\n" in response:
            print(f"Bot:\n{response}")
        else:
            print(f"Bot: {response}")