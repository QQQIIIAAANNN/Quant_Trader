"""讀取 config/ 下的 YAML 設定與專案路徑。"""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(relative: str) -> Path:
    return PROJECT_ROOT / relative


FORECAST = load_yaml(CONFIG_DIR / "forecast.yaml")
