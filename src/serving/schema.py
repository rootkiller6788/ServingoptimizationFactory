"""对象链：`Request → Strategy → Trace → Metrics → Trial`。

⚠️ **这条链就是本项目的全部状态。** 每个环节必须满足三件事：

1. **能序列化**（`to_dict`）—— 产物落盘就是把这条链写出去
2. **能重建**（`from_dict`）—— `explain` 从产物重建策略并**复算**指标，
   靠的是它。少了这条，「产物是一份可加载的配置」就只是句口号
3. **带稳定 id** —— `Request.rid` / `Strategy.sid` / `Trial.tid`。
   血缘 DAG 上的每一个节点都是这些 id

⚠️ **`Strategy` 的字段顺序是契约**：`sid` 的字符串形式按 `AXIS_ORDER` 拼接，
改顺序会让**所有**历史 id 失效。所以 `AXIS_ORDER` 只在一处定义（本模块），
别的地方一律引用它。

⚠️ 这里**不出现 `dict[str, Any]` 形状的策略**。搜索器采样出来的是裸值，
但一进模拟就必须是 `Strategy` —— 否则「哪些字段有默认值」「字段顺序是什么」
会散落在搜索器 / 模拟器 / 报告三处，而它们迟早会不一致。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable, Sequence

#: 策略维度的**唯一**顺序定义（`sid` / `describe` / 枚举都按它）
AXIS_ORDER: tuple[str, ...] = (
    "batch_size",
    "continuous",
    "prefill_chunk",
    "decode_batch",
    "priority",
    "max_wait_ms",
    "kv_budget_mb",
    "spec_depth",
    "draft_model",
    "admission",
)

#: 每个维度的取值域（`enumerate` 用它；`sample` 也用它）
#:
#: ⚠️ `kv_budget_mb` 的上界停在 1536：物理显存（8188 MB）减去权重（5130 MB）
#: 与框架（380 MB）后只剩约 2023 MB；再扣掉最重的草稿模型（615 MB）
#: 只剩约 1408 MB。更大的预算**会被物理上限夹住**而变成同一个点
#: （1536 与 2048 在 `small` 草稿下容量完全一样），
#: 留着它会让搜索空间里出现等价维：白吃预算，还会让前沿上冒出
#: 多个指标逐位相同的点。这条约束在加上草稿显存之后**变得更紧**了。
#: ⚠️ `prefill_chunk` 里 **80 与 96 是实测加上去的**，不是拍脑袋。
#: 这一格改过两次，两次都是被测量推翻的，两次都记下来：
#:
#: **第一次**：原来的取值是 `(0, 256, 512, 1024)`。做杠杆扫描时发现
#: `prefill_chunk` 有一个**内部最优**，而它整个落在网格缝里 ——
#: 网格上最好的点是 256，但 128 明显更好（跨 8 条流的中位 P99
#: 2369 ms vs 2653 ms，且 `128 胜 256` 是 7/8）。
#: 也就是说：**搜索器无论怎么搜都够不到好区域**，因为它根本不在空间里。
#: 这类缺陷在产物里完全看不出来 —— 前沿看上去正常，只是「不够好」。
#: 于是加了 128。
#:
#: **第二次**：后来把扫描做严（细扫 + **跨请求流**，`diagnostics/lever7.py`
#: 与 `lever8.py`），发现 128 **加错了位置**。跨 8 条请求流（单一口径，
#: 脚本 `diagnostics/lever8.py` 是这张表的**唯一**产出地）：
#:
#: | chunk | 8 条流上的 P99（overload_3x，单位 ms） | 中位 P99 |
#: | ---: | :--- | ---: |
#: | 64 | 2103 2059 2237 2178 2222 2157 1947 1986 | 2130 |
#: | **80** | 1877 2033 2163 2310 2165 2117 1793 1855 | **2075** |
#: | **96** | 2187 2020 2406 2376 2130 2147 1880 1933 | 2138 |
#: | 128 | 2431 2179 2689 2612 2307 2504 2241 2225 | 2369 |
#:
#: 逐条流比大小：**80 胜 128 是 8/8，96 胜 128 是 8/8**。
#: 也就是说 128 是这三档里**最差**的，而它是当时唯一被加进网格的那一档。
#: 真正的优区在 **[80, 96]**。
#:
#: ⚠️ 顺带一条更重要的读数：**argmin 不稳**。8 条流里 80 赢 4 次、
#: 96 赢 2 次、64 赢 1 次、112 赢 1 次，而**单条流内**「不同 chunk 的差」
#: 与「不同流的差」是同一个量级。所以「按一条请求流挑最优 chunk」
#: 这件事本身**不成立** —— 能站住的只有**方向**（明显比 128 小更好），
#: 不是某个具体点。网格只能覆盖到区间，不能承诺是峰。
#: 这一点写进了 README 附录 B。
#:
#: ⚠️ 补点这件事本身也有个坑：`diagnostics/lever6.py` 那张**单条流**的表
#: 把 `64` 报成最优 —— 只因为它的网格里**没有 80**。
#: 「表里谁最好」在缺少候选时是一个**没有意义的读数**。
#:
#: 0（不限量）保留在原处：它在本工作负载下是**最差**的一档
#: （prefill 一次全进，混批步把 decode 拖死），留着一个坏点是对的 ——
#: 搜索空间里全是好点的话，「搜索有没有用」就没有对照组了。
AXIS_DOMAIN: dict[str, tuple[Any, ...]] = {
    "batch_size": (4, 8, 16, 32, 64),
    "continuous": (True, False),
    "prefill_chunk": (0, 80, 96, 128, 256, 512, 1024),
    "decode_batch": (4, 8, 16, 32),
    "priority": ("fifo", "sjf", "srpt", "class"),
    "max_wait_ms": (100.0, 500.0, 2000.0, 100000.0),
    "kv_budget_mb": (256, 512, 1024, 1536),
    "spec_depth": (0, 2, 4, 6),
    "draft_model": ("none", "tiny", "small"),
    "admission": ("always", "kv_aware", "wait_aware"),
}


# --------------------------------------------------------------------------
# 请求
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Request:
    """一条推理请求。

    `priority` 是**优先级类别**（0 最高）。只有 `priority="class"` 的调度
    策略会读它 —— 别的策略看到它就跟没看到一样，这是刻意的：**优先级
    不是一个可以偷偷生效的隐藏变量**，它必须由策略显式启用。
    """

    rid: str
    arrival_s: float
    prompt_len: int
    output_len: int
    priority: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "rid": self.rid,
            "arrival_s": self.arrival_s,
            "prompt_len": self.prompt_len,
            "output_len": self.output_len,
            "priority": self.priority,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Request":
        return Request(
            rid=str(d["rid"]),
            arrival_s=float(d["arrival_s"]),
            prompt_len=int(d["prompt_len"]),
            output_len=int(d["output_len"]),
            priority=int(d.get("priority", 1)),
        )


# --------------------------------------------------------------------------
# 策略
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Strategy:
    """一条调度策略 —— **本项目的产物就是这个**。

    ⚠️ `frozen=True`：策略在模拟过程中**不可变**。需要「运行时调参」的是
    `adaptive` 那条路径（它维护自己的可变状态），而不是把 `Strategy` 改掉。
    这两件事混在一起会让「这个指标对应的是哪条策略」变成一笔糊涂账。
    """

    batch_size: int
    continuous: bool
    prefill_chunk: int
    decode_batch: int
    priority: str
    max_wait_ms: float
    kv_budget_mb: int
    spec_depth: int
    draft_model: str
    admission: str

    @property
    def sid(self) -> str:
        """稳定 id。按 `AXIS_ORDER` 拼接，**不含**派生量。

        ⚠️ 走缓存：`Strategy` 是冻结的（`frozen=True`），同一组维度值
        永远给出同一个 id。搜索器对每个候选都要算它（去重 / 日志 / 排序），
        而字符串拼接是纯开销。缓存键是**维度值元组**，不依赖对象身份。
        """
        return _sid_of(tuple(getattr(self, key) for key in AXIS_ORDER))

    def to_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in AXIS_ORDER}
        out["sid"] = self.sid
        return out

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Strategy":
        return Strategy(**{k: d[k] for k in AXIS_ORDER})

    def describe(self) -> str:
        return (
            f"batch={self.batch_size} "
            f"{'cont' if self.continuous else 'static'} "
            f"chunk={self.prefill_chunk or 'off'} "
            f"prio={self.priority} "
            f"wait={self.max_wait_ms:g}ms "
            f"kv={self.kv_budget_mb}MB "
            f"spec={self.spec_depth or 'off'}"
            f"{'/' + self.draft_model if self.spec_depth else ''} "
            f"adm={self.admission}"
        )


def _fmt_axis(value: Any) -> str:
    """把一个维度值格式化成 id 里的片段。

    ⚠️ `bool` 必须在 `int` 之前判：Python 里 `isinstance(True, int)` 为真，
    于是 `continuous=True` 会被格式化成 `1`，而 `decode_batch=1` 也是 `1`
    —— 两个语义完全不同的维度在 id 里长得一样。这是**只在拼接 id 时**
    才暴露的坑（值本身没错，错的是它的字符串形式）。
    """
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


@lru_cache(maxsize=65536)
def _sid_of(values: tuple[Any, ...]) -> str:
    """`Strategy.sid` 的缓存内核。键是维度值元组（`Strategy` 冻结 ⇒ 纯函数）。

    上限 65536：一次搜索的独立候选在数万量级，命中率足够；
    再大也只是把永远不再出现的候选留在内存里。
    """
    return "s:" + "|".join(_fmt_axis(v) for v in values)


# --------------------------------------------------------------------------
# 模拟记录
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Step:
    """模拟的一个时间步。

    ⚠️ `kind` 有四种取值，别合并：
    - `"prefill"`：只做 prefill（chunked 模式下可能是一块）
    - `"decode"`：只做 decode
    - `"mixed"`：prefill 块 + decode 混批（chunked prefill 的卖点）
    - `"idle"`：队列空、无人在跑 —— **也要记一步**，否则「GPU 空转率」
      这个读数无处可来（`L7-inferencefactory` 的教训：没记的读数算不出来）
    """

    t_s: float
    kind: str
    batch: int
    kv_tokens: int
    us: float
    accepted_tokens: int = 0


@dataclass(slots=True)
class ReqOutcome:
    """一条请求的结局。"""

    rid: str
    ttft_s: float | None
    finish_s: float | None
    output_tokens: int
    preempted: int
    rejected: bool

    @property
    def e2e_s(self) -> float | None:
        if self.finish_s is None:
            return None
        return self.finish_s - self._arrival

    _arrival: float = 0.0


@dataclass(slots=True)
class Trace:
    """一次模拟的完整记录。**指标全部从它导出，不许在别处另算一遍。**"""

    sid: str
    n_requests: int
    steps: list[Step] = field(default_factory=list)
    outcomes: list[ReqOutcome] = field(default_factory=list)
    vram_peak_bytes: float = 0.0
    kv_peak_tokens: int = 0
    makespan_s: float = 0.0
    policy_switches: list[dict[str, Any]] = field(default_factory=list)
    #: 准入被 KV 预算挡住的次数 —— **本项目真实会发生的现象**
    n_admission_blocked: int = 0
    #: decode 因 KV 满而被跳过的次数（KV 背压）。见 `simulate._admit` 的说明：
    #: 这是**保险丝**，正常情况下恒为 0。
    n_decode_stalled: int = 0
    #: 因「单条请求就装不下」而被永久拒绝的请求数（prompt+output > KV 容量）
    n_overflow: int = 0


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Metrics:
    """一次模拟的读数。

    ⚠️ `p99_*` 用 **nearest-rank** 而不是线性插值：
    `sorted[ceil(0.99·n) - 1]`。理由是插值会造出**没有任何请求经历过**的
    分位数 —— 一个 100 条请求的样本里，P99 插值出来可能是「第 98.01 条
    和第 99 条之间」，那个数不对应任何真实观测。nearest-rank 保证
    P99 一定等于某条请求的实测值，代价是它在小样本上偏保守。

    ⚠️ 样本为空时 `p99_*` 是 `NaN`。`NaN` **不许进产物**（它不是合法
    JSON），所以 `to_dict()` 把它记成 `null` —— 是「显式记为缺失」，
    不是「丢掉」：JSON 里 `null` 与「键不存在」不同，下游能区分
    「这个量算不出来」和「忘了写这个量」。
    """

    n_done: int
    n_rejected: int
    throughput_rps: float
    throughput_tps: float
    p50_ttft_ms: float
    p99_ttft_ms: float
    p99_tpot_ms: float
    p99_e2e_ms: float
    vram_peak_mb: float
    kv_peak_mb: float
    kv_budget_mb: float
    gpu_busy_frac: float
    mean_batch: float
    n_kv_blocked: int
    n_decode_stalled: int
    n_overflow: int

    def to_dict(self) -> dict[str, Any]:
        raw = {k: getattr(self, k) for k in Metrics.__dataclass_fields__}
        return {k: (json_float(v) if isinstance(v, float) else v)
                for k, v in raw.items()}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Metrics":
        out: dict[str, Any] = {}
        for k in Metrics.__dataclass_fields__:
            v = d[k]
            # `null` 还原成 NaN —— 与 `to_dict` 的映射严格互逆。
            # 只有浮点字段会被写成 null（整数计数永远不会是 NaN）。
            out[k] = float("nan") if v is None else v
        return Metrics(**out)


def json_float(x: float) -> float | None:
    """把 `NaN` / `±Infinity` 映射成 `None`。

    ⚠️ 这是一条**单向**映射，`from_dict` 里有严格互逆的还原。
    在别处「顺手」用它会让一个真实的 NaN 变成「没有这个数」，
    而两者在报告里长得一样 —— 所以只在序列化边界调用它。
    """
    return x if math.isfinite(x) else None


def nearest_rank(values: Sequence[float], q: float) -> float:
    """nearest-rank 分位数。空样本返回 `nan`（调用方必须处理）。"""
    if not values:
        return float("nan")
    xs = sorted(values)
    idx = max(0, math.ceil(q * len(xs)) - 1)
    return xs[min(idx, len(xs) - 1)]


# --------------------------------------------------------------------------
# 试验
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Trial:
    """一次「策略 → 指标」的评估记录。搜索器产出的就是它。

    `source` 记录**这条试验是谁提出来的**（搜索器名 / `"adaptive"` /
    `"ladder"`）。少了它，「搜索比随机好」这个判据就没有分母。
    """

    tid: str
    strategy: Strategy
    metrics: Metrics
    feasible: bool
    violations: tuple[str, ...]
    source: str
    rank: int = -1
    on_frontier: bool = False
    crowding: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tid": self.tid,
            "strategy": self.strategy.to_dict(),
            "metrics": self.metrics.to_dict(),
            "feasible": self.feasible,
            "violations": list(self.violations),
            "source": self.source,
            "rank": self.rank,
            "on_frontier": self.on_frontier,
            # ⚠️ 边界点的拥挤度是 `+inf`（NSGA-II 的定义），而 `inf`
            # **不是合法 JSON**。这里记成 `null` = 「无穷大」。
            # 不记成一个大数（比如 1e18）：那会让下游误以为它是一个
            # 可以参与算术的真实读数。
            "crowding": json_float(self.crowding),
        }


def objectives_of(m: Metrics) -> tuple[float, float, float]:
    """把指标压成**三个目标轴**：`(throughput ↑, p99_e2e ↓, vram ↓)`。

    ⚠️ 三个轴都取**「越大越好」**的统一方向（后两个已取负），
    这样支配判定只有一种写法。方向转换只在这一处发生 ——
    如果每个调用点自己 `-x`，迟早会有一处忘了取负，
    而那会**静默地**把前沿算反。
    """
    return (m.throughput_tps, -m.p99_e2e_ms, -m.vram_peak_mb)


#: 目标轴的名字与方向（报告 / 归一化 / 前沿导出都用它）
OBJECTIVE_AXES: tuple[tuple[str, int], ...] = (
    ("throughput_tps", 1),
    ("p99_e2e_ms", -1),
    ("vram_peak_mb", -1),
)


def trial_sort_key(t: Trial) -> tuple:
    """**确定的**排序键。任何「取最好的那个」的地方都用它。

    ⚠️ 不能只按指标排：两条策略指标完全相同时，顺序会落到
    `list` 的插入顺序上 —— 而插入顺序取决于搜索器的采样顺序，
    于是「最终选出的策略」会在两次运行之间漂移。加 `sid` 兜底。
    """
    o = objectives_of(t.metrics)
    return (-o[0], -o[1], -o[2], t.strategy.sid)
