"""ServingOptimizationFactory —— L7 调度子系统。

`Compute + Memory + Scheduling = Inference Runtime`（见 README 第七节）。
本项目是其中的 **Scheduling** 部分：**谁先跑、什么时候跑、批怎么组**。

与其他两个 L7 项目的边界（README 第七节要求「清晰而不是互相包含」）：

- `L7-inferencefactory`（已交付）：**稳态排队论**，回答「给定配置，P99 是多少」。
  它是**开环**的 —— 没有「什么时候重新组批」这个问题。
- `L7-kvcachefactory`（未开工）：**KV 分页 / 共享 / 驱逐**。
  本项目**只消费**「KV 预算」这个数，不实现分页、不做驱逐、不做抢占。
- 本项目：**离散事件模拟 + 策略搜索 + 在线闭环**，
  回答「改了调度，P99 和吞吐怎么变」。

⚠️ **全部读数是数字孪生**，不是实测（见 `model.py` 的模块文档）。
"""

from __future__ import annotations

#: 版本号 —— 会写进 `out/version.json`，用来判断两份产物是不是同一次运行
__version__ = "1.0.0"

__all__ = ["__version__"]
