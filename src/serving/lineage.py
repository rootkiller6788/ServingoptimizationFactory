"""血缘：**这份产物是从什么生成的**。

⚠️ 为什么这不是可有可无的元数据：本项目的核心声明是
「同一份配置跑两次，产物逐位相同」。没有血缘记录，
这句话**不可核对** —— 你无法判断两次运行的差异是来自代码变了、
配置变了、还是随机流变了。血缘把「不可核对」变成「一比就知道」。

记录四件事：

| 字段 | 回答的问题 |
| --- | --- |
| `code_fingerprint` | 是同一份代码吗 |
| `config_fingerprint` | 是同一份配置吗 |
| `workload.fingerprint` | 是**同一条请求流**吗 |
| `environment` | 是同一个 Python / 平台吗 |

⚠️ `workload.fingerprint` 是最重要的一条：它是「所有策略面对
同一条请求流」这个性质的**可核对证据**。没有它，那句话只是一个声明 ——
而一条无法核对的声明，与一条错误的声明，在产物里长得一样。

⚠️ 代码指纹用的是**工作区当前内容**（`src/` 下所有 `.py` 按路径排序后
逐个哈希再合起来），**不是 git 提交号**。理由不是「这里没有 git」——
工作区根确实是一个 git 仓库；理由是**提交号不覆盖未提交的改动**：
这个项目的文件目前都还没进版本控制（`git ls-files` 只列出 `README.md`），
拿提交号当指纹会得到一个**永远不变的常数**，那比没有指纹更糟 ——
它会让「代码变了」这件事在血缘里看不出来。工作区内容哈希更细，
代价是不记录历史。
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

from . import emit
from .config import PROJECT_ROOT, resolve

#: 血缘格式版本。**改了结构就要动它** —— 否则下游按老结构解析
#: 一份新产物时，缺字段会被当成「没有这个信息」而不是「格式变了」。
LINEAGE_VERSION = "1.0.0"


def code_fingerprint(src_dir: str | Path = "src") -> dict[str, Any]:
    """`src/` 下所有 `.py` 的合成指纹。

    ⚠️ 按**相对路径排序**后逐个哈希：`Path.rglob` 的返回顺序
    在不同文件系统上不保证一致，不排序的话同一份代码会算出两个指纹。
    """
    root = resolve(src_dir)
    if not root.exists():
        return {"combined": "", "n_files": 0, "files": {}}
    files: dict[str, str] = {}
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        files[str(p.relative_to(root)).replace("\\", "/")] = \
            emit.file_fingerprint(p, 12)
    combined = emit.fingerprint(files, 16)
    return {"combined": combined, "n_files": len(files), "files": files}


def environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.system(),
        "machine": platform.machine(),
        #: 第三方依赖：本项目**刻意为零**（见 README 第一节）。
        #: 显式记一个空列表，而不是省略这个键 —— 省略会让读者以为忘了记。
        "third_party_deps": [],
    }


def build(cfg: dict[str, Any], workload_summary: dict[str, Any],
          out_dir: str | Path | None = None,
          extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """组装血缘记录。"""
    out: dict[str, Any] = {
        "lineage_version": LINEAGE_VERSION,
        "project": "L7-servingoptimizationfactory",
        "config_fingerprint": emit.fingerprint(cfg, 16),
        "code": code_fingerprint(),
        "environment": environment(),
        "seed": int(cfg["seed"]),
        "deployment": dict(cfg["deployment"]),
        "workload": {
            "fingerprint": workload_summary.get("fingerprint", ""),
            "seed": workload_summary.get("seed"),
            "n": workload_summary.get("n"),
            "arrival_rate": workload_summary.get("arrival_rate"),
        },
        "project_root": str(PROJECT_ROOT),
    }
    if out_dir is not None:
        out["out_dir"] = str(out_dir)
    if extra:
        out["extra"] = extra
    return out
