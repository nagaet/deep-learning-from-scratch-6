# GPTモデルでテキストを生成し、利用可能な計算デバイスを選択するファイルです。
# generateはモデルのKV-Cacheを初期化してからプロンプトを処理し、生成したトークンをデコードして返します。
# import時には生成やデバイス選択を実行しません。
import torch
import torch.nn.functional as F


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=1000, temperature=1.0):
    model.eval()
    # 生成を開始するたびに、以前のKV-Cacheを破棄して新しいプロンプトから処理します。
    model.clear_cache()

    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt)
    ids = torch.tensor([ids], dtype=torch.long, device=device)

    generated_ids = ids
    next_id = ids

    for _ in range(max_new_tokens):
        if ids.size(1) > model.max_context_len:
            ids = ids[:, -model.max_context_len:]

        # use_cache=Trueで各トークンのK/Vをキャッシュに蓄積し、次のトークンを予測します。
        logits = model(next_id, use_cache=True)[:, -1, :]  # kv cache
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        if next_id.item() == tokenizer.end_token_id:
            break

        ids = torch.cat((ids, next_id), dim=1)
        generated_ids = torch.cat((generated_ids, next_id), dim=1)

    # プロンプトと生成済みトークンを保持し、終了トークンを除去してからデコードします。
    generated_ids = generated_ids[generated_ids != tokenizer.end_token_id]

    generated_text = tokenizer.decode(generated_ids.tolist())
    return generated_text

# CUDA、MPS、CPUの順に利用可能なデバイスを選択してtorch.deviceを返します。
def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')