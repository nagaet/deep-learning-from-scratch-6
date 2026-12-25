import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = r'''
import ast
import builtins
import importlib
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import tqdm

import codebot.model
import codebot.tokenizer
import codebot.utils
import storybot.model
import storybot.tokenizer
import storybot.utils

sys.dont_write_bytecode = True


def fail(*args, **kwargs):
    raise RuntimeError("top-level driver executed during import")


# 任意のOpenAI SDKは、パッケージのインストールやネットワーク接続なしでスタブを使います。
fake_openai = types.ModuleType("openai")
fake_openai.OpenAI = fail
sys.modules["openai"] = fake_openai

source_path = Path(sys.argv[1])
source = source_path.read_text(encoding="utf-8")
tree = ast.parse(source, filename=str(source_path))

# ファイルアクセスを拒否する前にimportを事前読み込みします。
# このステップでは対象のステートメントは実行せず、importされたモジュールだけを読み込みます。
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for alias in node.names:
            importlib.import_module(alias.name)
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        importlib.import_module(node.module)

code = compile(tree, str(source_path), "exec")

# モデル構築、テンソル/データのドライバ、描画、進捗表示をトラップします。
builtins.print = fail
builtins.input = fail
torch.tensor = fail
torch.randn = fail
torch.rand = fail
torch.randint = fail
torch.nn.Linear = fail
torch.nn.Embedding = fail
torch.utils.data.DataLoader = fail
torch.load = fail
torch.save = fail
np.array = fail
np.asarray = fail
np.fromfile = fail
np.memmap = fail
np.load = fail
np.save = fail
np.savez = fail
np.random.randn = fail
plt.savefig = fail
plt.show = fail
plt.figure = fail
plt.subplots = fail
plt.plot = fail
plt.hist = fail
tqdm.tqdm = fail
codebot.model.GPT = fail
codebot.tokenizer.BPETokenizer.load_from = staticmethod(fail)
codebot.tokenizer.train_bpe = fail
codebot.utils.generate = fail
storybot.model.GPT = fail
storybot.tokenizer.BPETokenizer.load_from = staticmethod(fail)
storybot.tokenizer.train_bpe = fail
storybot.utils.generate = fail


class DenySet(dict):
    def __setitem__(self, key, value):
        fail()


plt.rcParams = DenySet()

# ソースと対象のimportは既に読み込み済みです。
# その後のファイル/ネットワークアクセスは、import機構ではなく対象の副作用です。
denied_events = {
    "open", "os.open", "os.remove", "os.unlink", "os.rename", "os.replace",
    "os.mkdir", "os.makedirs", "os.rmdir", "os.symlink", "os.link",
    "os.truncate", "os.chmod", "os.chown", "os.listdir", "os.scandir",
    "socket.connect", "socket.getaddrinfo", "subprocess.Popen",
    "os.system", "os.exec", "os.spawn", "os.fork", "os.forkpty",
}


def audit(event, args):
    if event in denied_events:
        fail()


sys.addaudithook(audit)
module = types.ModuleType("import_probe_target")
module.__file__ = str(source_path)
module.__package__ = ""
exec(code, module.__dict__)
'''


def run_import_probe(relative_path):
    result = subprocess.run(
        [sys.executable, "-c", PROBE, str(ROOT / relative_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
