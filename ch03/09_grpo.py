# このファイルでは、生成した応答の報酬とアドバンテージを使ってGRPOで学習します。
import os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append('.')

from itertools import cycle
import re
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
from codebot.model import GPT
from codebot.tokenizer import BPETokenizer
from codebot.utils import generate, get_device


# データセット
class GRPODataset(Dataset):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.data = []
        # 1〜9の組み合わせから81個の足し算問題を作り、プロンプトと正解をdataに格納します。
        for i in range(1, 10):
            for j in range(1, 10):
                prompt = f"### Instruction:\n{i}+{j}=\n\n### Response:\n"
                ground_truth = i + j
                self.data.append((prompt, ground_truth))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def get_batch(self, prompts, responses, device):
        all_ids = []
        all_masks = []

        for prompt, response in zip(prompts, responses):
            prompt_ids = self.tokenizer.encode(prompt)
            response_ids = self.tokenizer.encode(response)

            # プロンプトと応答を結合したidsと、プロンプト0・応答1のmaskを作ります。
            ids = prompt_ids + response_ids
            mask = [0] * len(prompt_ids) + [1] * len(response_ids)

            all_ids.append(ids)
            all_masks.append(mask)

        # パディング
        # バッチ内で最も長い系列に合わせ、idsとmaskを0でパディングします。
        max_len = max(len(ids) for ids in all_ids)
        padded_ids = []
        padded_masks = []
        for ids, mask in zip(all_ids, all_masks):
            pad_len = max_len - len(ids)
            padded_ids.append(ids + [0] * pad_len)
            padded_masks.append(mask + [0] * pad_len)

        # idsはlong、maskはfloatで、どちらも形状 (B, max_length) のテンソルです。
        ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
        mask = torch.tensor(padded_masks, dtype=torch.float, device=device)

        return ids, mask


# 報酬関数
def calculate_reward(ground_truth, response):
    try:
        # 応答から整数（負の数も含む）を抜き出し、最後の数値を予測値にします。
        matches = re.findall(r'(-?\d+)', response)
        if matches:
            predicted = int(matches[-1])  # 最後の数値を取得
            # 予測値が正解と一致すれば1.0、一致しなければ0.0の報酬を返します。
            return 1.0 if predicted == ground_truth else 0.0
        # 数値がない場合は報酬0.0を返します。
        return 0.0
    except:
        return 0.0


# グループ生成
def generate_group(model, tokenizer, prompts, gts, group_size):
    all_prompts = []
    all_responses = []
    all_advantages = []

    for prompt, gt in zip(prompts, gts):
        # 1つのプロンプトに対してgroup_size個の応答を生成します。
        responses = []
        for _ in range(group_size):
            # モデルで応答を生成し、プロンプト部分を除いて応答だけを保持します。
            full_text = generate(model, tokenizer, prompt, temperature=1.0)
            response = full_text[len(prompt):]
            responses.append(response)

        # rewardsとadvantagesは形状 (group_size,) のテンソルで、advantagesは報酬から平均を引いた値です。
        rewards = torch.tensor([calculate_reward(gt, r) for r in responses])
        advantages = rewards - rewards.mean()

        for response, advantage in zip(responses, advantages):
            all_prompts.append(prompt)
            all_responses.append(response)
            all_advantages.append(advantage)

    return all_prompts, all_responses, torch.stack(all_advantages)

# 損失関数
def compute_probs(model, ids):
    # logitsは各位置の語彙スコアで、形状は (B, C, V) です。
    logits = model(ids)  # (B, C, V)
    # 最後の位置を除いたlogitsをsoftmaxし、形状 (B, C-1, V) の確率分布にします。
    probs = F.softmax(logits[:, :-1, :], dim=-1)  # (B, C-1, V)
    # idsを1トークン先にずらして、形状 (B, C-1) の正解IDにします。
    labels = ids[:, 1:]  # (B, C-1)

    # 各位置の正解IDに対応する確率を集めて、形状 (B, C-1) のtoken_probsにします。
    token_probs = torch.gather(
        probs, dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)  # (B, C-1)

    return token_probs

def grpo_loss(model, old_model, ids, mask, advantages, epsilon=0.2):
    # 現在モデルの各トークンの確率
    # 現在モデルと古いモデルから、同じトークンの確率を計算します。
    probs = compute_probs(model, ids)
    # 古いモデルの各トークンの確率
    # 古いモデルの確率は勾配を計算せずに取得します。
    with torch.no_grad():
        old_probs = compute_probs(old_model, ids)

    # トークンごとの確率比（0除算防止のため微小値を加算）
    # ratioは現在の確率と古い確率の比で、形状は (B, C-1) です。
    ratio = probs / (old_probs + 1e-8)
    # advantagesを末尾に次元を加えて (N, 1) にし、各トークンに掛けられるようにします。
    advantages = advantages.unsqueeze(-1)

    # ratioにadvantagesを掛けた元の更新目標を計算します。
    unclipped = ratio * advantages
    # ratioを1±epsilonの範囲にクリッピングして、更新を制限します。
    clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages

    # maskも1トークン先にずらし、応答トークンだけを損失に反映します。
    mask = mask[:, 1:]  # マスクもシフト
    # 2つの更新目標の小さい方を選び、maskを適用します。
    token_objective = torch.min(unclipped, clipped) * mask

    # サンプル数 (batch_size × group_size) で正規化
    # トークン目的関数の合計をサンプル数で割り、負号を付けて損失にします。
    n_samples = ids.size(0)  # batch_size × group_size
    return -token_objective.sum() / n_samples


# 設定
device = get_device()
tokenizer_path = 'codebot/merge_rules.pkl'
sft_model_path = 'codebot/model_sft.pt'
grpo_model_save_path = 'codebot/model_grpo.pt'

# ハイパーパラメータ
learning_rate = 7e-6
max_iters = 500
n_update_per_generation = 2  # 同じ生成データに対しての更新回数
eval_interval = 10
epsilon = 0.2  # クリッピング範囲
group_size = 8  # グループサイズ
batch_size = 32

if __name__ == "__main__":
    # 初期化
    tokenizer = BPETokenizer.load_from(tokenizer_path)
    model = GPT.load_from(sft_model_path, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # 現在のモデルとは別に、生成と更新の基準になる古いモデルを用意します。
    old_model = GPT.load_from(sft_model_path, device=device)  # 古いモデル
    old_model.eval()

    dataset = GRPODataset(tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    data_iter = cycle(dataloader)

    # 学習ループ
    accuracies = []
    current_accuracy = 0.0
    pbar = tqdm(range(max_iters))

    for i in pbar:
        # バッチデータを取得
        prompts, gts = next(data_iter)

        # 古いモデル（old_model）を更新
        # 現在のモデルの重みを古いモデルにコピーして、生成の基準を更新します。
        old_model.load_state_dict(model.state_dict())

        # 古いモデルで複数サンプルを生成し、報酬とアドバンテージを計算
        # 古いモデルでグループ内の応答を生成し、報酬とadvantagesを計算します。
        all_prompts, all_responses, all_advantages = generate_group(
            old_model, tokenizer, prompts, gts, group_size
        )

        # バッチデータを作成
        # 生成した応答をidsとmaskに変換し、advantagesをdeviceに移します。
        ids, mask = dataset.get_batch(all_prompts, all_responses, device)
        all_advantages = all_advantages.to(device)

        # 生成データに対して複数回更新
        # 生成データを使ってn_update_per_generation回、損失を計算してモデルを更新します。
        for _ in range(n_update_per_generation):
            optimizer.zero_grad()
            loss = grpo_loss(model, old_model, ids, mask, all_advantages, epsilon)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 勾配クリッピング
            optimizer.step()

        # 定期的に評価
        # 定期的に全データで生成と報酬計算を行い、正解率を記録します。
        if i % eval_interval == 0:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for prompt, gt in dataset.data:
                    response = generate(model, tokenizer, prompt, temperature=0)
                    reward = calculate_reward(gt, response)
                    correct += reward > 0
                    total += 1
            model.train()
            current_accuracy = correct / total * 100
            accuracies.append(current_accuracy)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{current_accuracy:.1f}%'})

    # 学習済みモデルを保存
    # 学習済みのGRPOモデルを指定したパスに保存します。
    model.save(grpo_model_save_path)

    plt.figure()
    steps = list(range(0, len(accuracies) * eval_interval, eval_interval))
    plt.plot(steps, accuracies)
    plt.xlabel('Iteration')
    plt.ylabel('Accuracy (%)')
    plt.title('GRPO Training')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("loss_grpo.png")