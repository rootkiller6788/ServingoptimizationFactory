"""一次性脚本：把 `DEFAULTS` 落成 `configs/default.json`。

**为什么用脚本生成而不是手写**：手写必然会漂移，
而 `assert_defaults_match_file()` 会在每次 `run` 时把它变成一条红判据 ——
与其等它红，不如一开始就保证一致。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving.config import DEFAULTS, resolve  # noqa: E402

target = resolve("configs/default.json")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(
    json.dumps(DEFAULTS, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(f"wrote {target}")
