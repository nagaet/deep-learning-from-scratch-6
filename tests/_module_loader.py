import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative_path):
    path = ROOT / relative_path
    previous_cwd = Path.cwd()
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        # 一部の章のスクリプトはimport時にカレントディレクトリを変更するため、テスト実行用のディレクトリに戻します。
        os.chdir(previous_cwd)
