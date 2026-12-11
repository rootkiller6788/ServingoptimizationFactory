"""在线自适应调度器：**`Metrics → Adjust Policy` 的闭环**。

⚠️ 这是 README 里那句「区别于配置一个 vLLM 实例」的核心：

> 注意最后一步回到 Scheduler —— 这不是一条直线流水线，
> 而是**由运行时指标反馈调节调度策略的闭环**。

静态配置（哪怕它是搜出来的最优配置）是**开环**的：它假设负载是稳定的。
真实服务不是。闭环的价值就在这里。

---

## ⚠️ 调哪个维度：这一节是**实测**定的，不是推理定的

第一版按「教科书直觉」选了 `batch_size`（大负载加大批、小负载减小批）。
**实测证明这个直觉在本部署里是错的**，错在两处，两处都要记下来：

1. **`batch_size` 在这个部署里是惰性的。** 扫 `batch_size ∈ {4,8,16,32,64}`
   发现 **8/16/32/64 的吞吐与 P99 逐位相同**。原因是真正的约束是 **KV 池**：
   本部署 `kv_budget_mb=256` → 容量 1953 token，而一条请求要承诺
   `prompt + output ≈ 373` token ⇒ **同时只能有约 5 条在跑**。
   批上限是 16 还是 64 根本轮不到它生效。`decode_batch` 同理
   （≥8 之后逐位相同）。
2. **`admission_frac` 只会延迟准入，不会甩掉负载。** 被预算挡住的请求
   留在队列里等（只有 `max_wait_ms` 超时才真的拒绝）。所以它**降低并发
   却不减少工作量** —— 直接压低吞吐，而队列一点没短。实测把推荐基准的
   P99 从 26628 ms 推到 29112 ms。

真正有效的杠杆是 **`prefill_chunk`**（一步 prefill 的 token 预算）。
它的语义就是调度器**每步**的一个决策，所以它天然是运行时可调的。
但它的响应曲线**不是光滑的**，这一点是这一轮最重要的实测读数。

下表是**跨 8 条请求流**测的，一次测全、单一口径 ——
产出脚本 `diagnostics/lever8.py`（表只在那里算，这里只引用）。
口径：基准 = `out/strategy.json` 里的推荐策略；场景 = `overload_3x`；
8 条流 = 顶层 seed `20261003` 与 `1..7`。

| chunk | 8 条请求流上的 P99（ms） | 中位 P99 | 中位吞吐 |
| ---: | :--- | ---: | ---: |
| 0 | 2716 3102 3381 3171 2815 2848 2556 2760 | 2831 | 223.0 |
| 64 | 2103 2059 2237 2178 2222 2157 1947 1986 | 2130 | 251.6 |
| **80** | 1877 2033 2163 2310 2165 2117 1793 1855 | **2075** | **257.7** |
| **96** | 2187 2020 2406 2376 2130 2147 1880 1933 | 2138 | 253.6 |
| 112 | 2196 2256 2557 2463 2233 2067 1989 2143 | 2215 | 247.6 |
| 128 | 2431 2179 2689 2612 2307 2504 2241 2225 | 2369 | 245.0 |
| 144 | 2497 2209 2666 2432 2587 2257 2264 2251 | 2348 | 240.6 |
| 160 | 2297 2361 2726 2412 2632 2178 2318 2264 | 2340 | 237.7 |
| 256 | 2893 2655 3093 2651 2797 2395 2485 2453 | 2653 | 231.2 |
| 512 | 3021 3012 3049 3127 2916 2808 2644 2836 | 2964 | 225.6 |

三条读数，第三条推翻了前两条想说的话：

1. **有内部最优**：两端都差。太小（`0`）一步 prefill 全进、混批步把
   decode 拖死，中位吞吐掉到 223.0（对比 80 档的 257.7）；
   太大（`512`）混批步太贵，中位吞吐 225.6、中位 P99 2964。
2. **128 不是那个最优。** 逐条流比大小：**80 胜 128 是 8/8，
   96 胜 128 是 8/8**。128 是这三档里最差的 —— 而它正是上一轮
   「实测加上去」的那一档（见 `schema.AXIS_DOMAIN`）。
   加点的方向对，位置错了。
3. ⚠️ **argmin 不稳，所以「最优 chunk」不是一个稳定对象。**
   8 条流里 80 赢 4 次、96 赢 2 次、64 赢 1 次、112 赢 1 次；而
   **单条流内**不同 chunk 的差与**不同流之间**的差是同一个量级
   （chunk=80 跨流 1793~2310，而同一档位在相邻两块上的 p95 差到过 71%）。
   于是「在一条请求流上比两个相邻档位」这件事，**信噪比是不够的** ——
   这正是下面控制器设计要面对的硬约束，也是它必须能**弃权**的原因。

⚠️ 顺带暴露了一个**空间设计缺陷**（已修，但值得记）：`AXIS_DOMAIN["prefill_chunk"]`
原来是 `(0, 256, 512, 1024)`，最优区整个落在网格缝里；第一次补了 128，
第二次跨流复测发现该补的是 **80 与 96**。两次都是「网格里没有的东西，
搜索器永远搜不到」，而产物里看不出来 —— 前沿看上去正常，只是不够好。
补点这件事本身也有个坑：`lever6` 那张**单条流**的表把 `64` 报成最优，
只因为它的网格里**没有 80** —— 表里「谁最好」在缺少候选时是一个
没有意义的读数。

## 控制律：在线一维爬山（**块 A/B**，不是单窗比较）

最优位置未知且随时间漂移，所以控制器**不被告知**最优点，而是自己找：

- 保持一个「现任档」`arm` 与一个方向 `dir`；
- 每轮跑 `probe_period` 个窗口的**利用块**（现任档），
  再跑 `probe_period` 个窗口的**探测块**（挑战者 `arm + dir`）；
- 两侧**各采满同样多的窗口**，然后比**均值**。挑战者明显更好就移动，
  否则掉头；两侧都否决过就转成纯利用。

判据是**字典序**（可行性 → p95），不做标量化 ——
标量化只允许出现在搜索器内部，绝不上决策路径。

⚠️ **只用相邻档比较，不做全局择优**：一次运行里负载是**非平稳**的
（前半段稳态、后半段超载），所以「早期试过的档」与「现在试的档」
分数不可比 —— 全局择优会把时间差异读成策略差异。相邻比较天然免疫这一点。

### 三道闸，每一道都是被一次实测逼出来的

1. **预热闸（一次性锁存）** —— 系统还没开始真的服务时不做任何判决。
   判据是「本窗口完成了多少条请求」，不是「第几个窗口」。
2. **余量闸** —— 只在系统**处于 SLO 之内**时做实验。
   持续超载下的比较**不可信**：队列深时，本窗口完成的请求是很多个窗口
   之前进入系统的，它们的延迟反映的是**当时的** chunk。而且探索本身有代价
   （批型来回变），实测振荡运行的 P99 比**任何一个**固定档都差。
   规则是「火里不做实验」。
3. **弃权闸** —— 两侧样本量不等时**不做判决**（`n_abstain` 计数）。
   块长相等是 A/B 的前提；不齐时的均值之差里混着「谁采得久」，
   那个比较是不可判的。宁可不动，也不要基于它改策略。

⚠️ **自适应不保证赢。** 它增加的是**对负载变化的响应能力**，
代价是探索期会用到次优档。加上上面第 3 条读数（信噪比不足），
本项目的诚实结论是：**闭环能把一个明显调坏的起点拉回来，
但不能保证在任意起点上比固定档更好。** 判据是三条**互不蕴含**的读数：
1. 稳态场景下两者的吞吐差（自适应可能略低）
2. 扰动场景下 P99 的差距
3. 策略切换次数 + 探测次数 + 弃权次数（= 闭环**真的在动**、
   而且**知道什么时候不该动**的证据）
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from .schema import AXIS_DOMAIN, Strategy


def _pct(values: list[float], q: float) -> float:
    """nearest-rank 分位数（与 `metrics.nearest_rank` 同口径）。

    ⚠️ 与 `metrics` 里那份是**同一算法**，但不 import 它 ——
    控制器必须能在没有完整 `Metrics` 的情况下工作（它每步都在跑）。
    两处口径必须一致，这一点由 `invariants.py` 里的一条用例盯着：
    「控制器看到的分位数」与「报告里算的分位数」在同一批样本上必须相等。
    """
    if not values:
        return float("nan")
    xs = sorted(values)
    idx = max(0, math.ceil(q * len(xs)) - 1)
    return xs[min(idx, len(xs) - 1)]


def _mean(slot: dict[str, float]) -> dict[str, float]:
    """把累加槽折成均值。

    `p95` 用 `p95n`（真的记到了 p95 的窗口数）而不是 `n` 做分母 ——
    有窗口里一条请求都没完成，`p95` 是 `nan`，那些窗口不该拉低均值。
    """
    n = max(1.0, slot["n"])
    pn = max(1.0, slot["p95n"])
    return {
        "feasible": slot["feas"] / n,
        "done": slot["done"] / n,
        "p95": slot["p95"] / pn,
        "queue": slot["q"] / n,
    }


def chunk_ladder(base_chunk: int) -> list[int]:
    """控制器可选的 `prefill_chunk` 档位。

    ⚠️ 档位**直接取自 `AXIS_DOMAIN`**，不另立一份配置。理由：
    控制器的每个动作都必须能写回成一个**合法的策略**（否则「运行时的策略」
    就成了策略空间之外的东西，报告里也没法把它和搜索出来的点放在一起比）。
    另立一份还会漂移 —— 空间改了档位没改，而产物里看不出来。
    """
    ladder = sorted(set(int(c) for c in AXIS_DOMAIN["prefill_chunk"])
                    | {int(base_chunk)})
    return ladder


class AdaptiveController:
    """在 `prefill_chunk` 的档位阶梯上做在线爬山。

    它实现 `simulate.Controller` 协议：每步 `observe`，下一步 `current`。
    """

    def __init__(self, base: Strategy, cfg: dict[str, Any]) -> None:
        self.base = base
        self.cfg = cfg["adaptive"]
        #: SLO 直接读 `cfg["slo"]`，**不另立一份**：同一张表里两个对象
        #: 必须同一口径，而「控制器眼里的 SLO」与「判据用的 SLO」
        #: 一旦分叉，产物里看不出来。
        self.slo_ms = float(cfg["slo"]["p99_e2e_ms_max"])

        self.ladder = chunk_ladder(int(base.prefill_chunk))
        self.arm = self.ladder.index(int(base.prefill_chunk))
        self.dir = 1
        self.step_i = 0
        self.switches: list[dict[str, Any]] = []

        w = int(self.cfg["window_steps"])
        self.lat: deque[float] = deque(maxlen=w)
        self.queue: deque[float] = deque(maxlen=w)
        self.kv_util: deque[float] = deque(maxlen=w)

        self._last_reason = ""
        self._switched = False
        self._last_done = 0
        self._win_done = 0
        self._win_i = 0

        # ---- 块状态机（显式计数，不用模运算）---------------------------
        #: ⚠️ 第一版用 `phase = (blk // period) % 2` 从 `step_i` 反推块相位。
        #: 那个写法**错了**，而且错得很隐蔽：块边界与「窗口记账」相差一格，
        #: 于是两侧的样本量根本不等 —— 实测到的比较是
        #: **1 个窗口 vs 2 个窗口**（块长本该是 4），
        #: 判决完全由单窗运气决定。显式计数让「两侧各采了 `period` 个窗口」
        #: 变成可以直接断言的不变量，而不是从算术里推出来的东西。
        self._period = max(2, int(self.cfg["probe_period"]))
        self._blk_kind = "exploit"
        self._blk_left = self._period
        #: 本块实际生效的档位下标（利用块 = 现任档，探测块 = 挑战者）。
        self._blk_arm = self.arm
        self._challenger: int | None = None
        #: **配对证据**：每一轮记录一次 `挑战者块均值 − 现任块均值`（p95）。
        #: ⚠️ 为什么是「配对差」而不是「连续获胜」：
        #: 实测过「要求连续赢 2 轮」—— 它确实挡住了假动作，
        #: 但也让控制器**完全动不了**（16~29 次探测、0 次切换）：
        #: 一次运行里能探测的轮数本来就只有十几次，
        #: 「连续」这个条件把可用样本砍到只剩连续段，太浪费。
        #: 配对差用**全部**轮次的证据，而且两侧是时间相邻的块，
        #: 负载的慢变趋势在相减时**对消** —— 这正是要防的东西。
        #: 累加键是 `(arm, dir)`：换了现任档或掉了头就重新开始记。
        self._ev_key: tuple[int, int] | None = None
        self._ev: list[float] = []

        #: 预热闸的**锁存位**。
        #: ⚠️ 第一版把预热判据**每窗重估**，于是突发里「完成数不足」的
        #: 窗口被静默跳过、还会把 `_active_arm` 打回现任档 ——
        #: 探测块被从中间腰斩，两侧样本又短又不相邻。
        #: 预热是「系统开始真的在服务了没有」这个**一次性**问题，
        #: 一旦成立就不再回头（锁存）。
        self._warm = False
        #: 被否决过的探索方向。两侧都被否决 ⇒ 确认局部最优 ⇒ 停止探测。
        self._rejected: set[int] = set()
        self.converged = False
        #: 探测块数 —— 与 `switches` 分开记：探测是测量动作，
        #: 采纳才是策略切换。混在一起会让切换次数失去意义。
        self.n_probes = 0
        #: 弃权/跳过次数：**三种不同的原因**分开记 —— 含义完全不一样。
        #: - `n_skip_quiet`：利用块里几乎没有排队 ⇒ 杠杆惰性，
        #:   **连探测块都不开**（省下一次必然无信号的实验）；
        #: - `n_abstain_uneven`：两侧样本量不等 ⇒ 均值之差里混着「谁采得久」；
        #: - `n_abstain_quiet`：探测块本身落在了静默区间 ⇒ 判据无效。
        #: 合计记在 `n_abstain` 里。这些是**会真的触发**的保险丝，
        #: 必须记进产物 —— 一条从不触发的保险丝与没有保险丝无法区分。
        self.n_skip_quiet = 0
        self.n_abstain_uneven = 0
        self.n_abstain_quiet = 0
        #: 静默闸的门限：平均排队长度低于它就认为「没有争用」。
        self.q_min = float(self.cfg["min_queue_depth"])
        #: 余量闸的上界：`headroom_frac × SLO`。取 1.0 = 只要没超 SLO 就探。
        self.p95_ceiling = (float(self.cfg["headroom_frac"])
                            * self.slo_ms)
        #: **趋势闸**：上一个利用块的平均排队长度。队列还在涨就不做实验。
        self._prev_block_q: float | None = None
        self.n_skip_growing = 0
        #: 本轮观测累加：`arm -> {"n": 窗口数, "feas": 可行窗口数,
        #: "done": 完成数之和, "p95": 窗口 p95 之和}`。
        #: ⚠️ 用**均值**而不是指数滑动平均：滑动平均的权重集中在最早的
        #: 那个样本上（`ema=0.4` 时首样本占 40%），而一轮只有几个窗口，
        #: 于是比较实际上由「第一窗的运气」决定。实测正是它让
        #: 控制器把明显更差的档位判成更好。均值不偏。
        self.obs: dict[int, dict[str, float]] = {}
        self._active_arm = self.arm

    # ---- Controller 协议 -------------------------------------------------

    @property
    def n_abstain(self) -> int:
        """弃权总数（三种原因之和）。"""
        return (self.n_abstain_uneven + self.n_abstain_quiet)

    def observe(self, info: dict[str, Any]) -> None:
        self.step_i += 1
        for v in info.get("completed_latency_s", []) or []:
            self.lat.append(float(v))
        self.queue.append(float(info.get("queue_len", 0)))
        cap = max(1, int(info.get("kv_capacity", 1)))
        self.kv_util.append(float(info.get("kv_used", 0)) / cap)

        n_done = int(info.get("n_done", 0))
        self._win_done += max(0, n_done - self._last_done)
        self._last_done = n_done

        self._switched = False
        self._win_i += 1
        if self._win_i >= max(1, int(self.cfg["window_steps"])):
            self._decide()
            self._win_i = 0
            self._win_done = 0

    def current(self) -> dict[str, Any]:
        #: ⚠️ 返回的是 `_active_arm`，**不是 `arm`**。
        #: `arm` 是「现任档」（被采纳的那个），`_active_arm` 是
        #: 「本窗口实际生效的那个」—— 探测块里两者**不同**。
        #: 第一版这里写成 `self.arm`，于是探测块根本没换档：
        #: 两侧测的是同一个档位，A/B 比较退化成「噪声 vs 噪声」，
        #: 判决全靠运气。实测的表现是控制器在一个**明显更差**的起点上
        #: （`chunk=0`，而 128 在四个场景里 P99 低 22%~37%）「收敛」了，
        #: 一次都没动。这类 bug 在产物里完全看不出来 ——
        #: 切换次数、探测次数、收敛标志全都正常。
        return {
            "batch_size": self.base.batch_size,
            "decode_batch": self.base.decode_batch,
            "prefill_chunk": self.ladder[self._active_arm],
            "spec_depth": self.base.spec_depth,
            "draft_model": self.base.draft_model,
            "kv_budget_mb": self.base.kv_budget_mb,
            "admission_frac": 1.0,
            "_switched": self._switched,
            "_reason": self._last_reason,
        }

    # ---- 决策 -----------------------------------------------------------

    def _decide(self) -> None:
        """一个窗口结束：给刚过去的档位记一笔，然后决定下一个窗口用哪一档。

        状态机（刻意保持小）：

        - `arm` —— **现任档**（真正被采纳的那个）；
        - `dir` —— 当前探索方向（+1 / -1）；
        - `_in_probe` —— 现在是不是**探测块**。

        ## 为什么是「分块 A/B」而不是「每 4 窗探一次」

        第一版是「每 4 个窗口探 1 窗，拿那一窗跟现任档的滑动平均比」。
        实测它**判错过**：一个明显更好的档位被否决，控制器卡在坏档上不动。
        原因是比较的两侧样本量差太多、且窗口级 p95 波动本来就大 ——
        单窗的运气盖过了档位之间的真实差异。

        现在改成：每轮 `probe_period` 个窗口跑现任档、再 `probe_period`
        个窗口跑挑战者，**两侧都从零开始采样**，然后比**均值**。
        这是一个标准的 A/B 块设计：两侧样本量相等、时间相邻，
        非平稳性对两侧的影响对称。

        ## 判据是字典序，不是加权求和

        本项目的一条硬规矩：**标量化只允许出现在搜索器内部，
        绝不上决策路径**。加权求和会把「不可行但吞吐高」算成好点，
        于是控制器会主动跑到 SLO 之外去 —— 约束项存在的意义被抹掉。

        ## `switches` 只记「现任档真的移动了」

        探测是**测量动作**，把它算成策略切换会让 `n_policy_switches`
        变成「控制器有多爱动」，而它要回答的是「闭环有没有真的改变策略」。
        探测块数单独记在 `n_probes` 里，两者分开才读得出区别。
        """
        recent = [v * 1000.0 for v in self.lat]
        p95 = _pct(recent, 0.95)
        #: ⚠️ **预热期不决策，而且只判一次（锁存）。**
        #: 第一版没有这道闸，控制器在第 9 个窗口（系统几乎是空的：
        #: 队列 0.12、KV 利用率 0.18）就做了第一次比较，
        #: 而空系统里 `chunk=0`（不限量）的 TTFT 最短 ⇒ 它一头栽进
        #: **最差**的那一档，然后因为已经「收敛」再也不出来。
        #: 实测该档在超载下 P99 比 128 高 51%。
        #: 判据用「本窗口完成了多少条请求」而不是「第几个窗口」：
        #: 前者是**系统真的在服务**的证据，后者只是时间 ——
        #: 而预热期有多长取决于负载，不该硬编码。
        #: ⚠️ 但判据只能**判一次**。第二版把它写成每窗重估，
        #: 结果是突发场景里完成数不足的窗口被静默跳过、
        #: 且 `_active_arm` 被打回现任档 —— 探测块从中间腰斩。
        #: 「系统开始服务了吗」是一次性问题，答案是「是」之后不会再变。
        if not self._warm:
            if self._win_done < int(self.cfg["min_window_done"]):
                self._active_arm = self.arm
                self._switched = False
                self._last_reason = ""
                return
            self._warm = True

        self._switched = False
        self._last_reason = ""

        # ---- 给**刚结束的那个窗口**记账 ---------------------------------
        #: `_active_arm` 是那个窗口实际生效的档位，所以归属是明确的。
        a = self._active_arm
        slot = self.obs.setdefault(
            a, {"n": 0.0, "feas": 0.0, "done": 0.0, "p95": 0.0, "p95n": 0.0,
                "q": 0.0})
        slot["n"] += 1
        #: ⚠️ `feas` 用的是**真 SLO**，不是余量闸的收紧上界：
        #: 前者是「这个档位合不合格」（判据），后者是「现在该不该做实验」
        #: （测量条件）。两者混用会让 `_verdict` 的可行性比较口径漂移。
        slot["feas"] += 1.0 if (recent and p95 <= self.slo_ms) else 0.0
        slot["done"] += float(self._win_done)
        #: 排队长度也要按块记 —— 静默闸要用它（见 `_adjudicate`）。
        slot["q"] += (sum(self.queue) / len(self.queue)) if self.queue else 0.0
        if recent and math.isfinite(p95):
            slot["p95"] += p95
            slot["p95n"] += 1

        # ---- 块推进 ----------------------------------------------------
        self._blk_left -= 1
        if self._blk_left > 0:
            self._active_arm = self._blk_arm
            return

        # 块结束：探测块先判决，然后开下一个块。
        if self._blk_kind == "probe":
            self._adjudicate(recent, p95)
        self._start_next_block(recent, p95)

    def _start_next_block(self, recent: list[float], p95: float) -> None:
        """一个块结束：下一个块跑探测还是回到利用。

        ⚠️ **`obs` 只在「利用块开始」时清零**，那是**一轮的起点**。
        清零点放错一次就会静默失效，两个方向都试过：
        - 放在**探测块**开始时（第一版）：把利用块刚采的样本一起清掉，
          判决时现任档**一个样本都没有** ⇒ 每次都弃权，
          控制器一次都不动（产物里表现为 `n_probes=8, n_switches=0`，
          看起来像「已经收敛」）。
        - 放在**利用块**开始时（现在）：一轮 = 利用块采 `arm`、
          探测块采挑战者，两侧样本量天然相等，`obs` 里也只有本轮数据。
        """
        if self._blk_kind == "exploit" and not self.converged:
            #: **探索预算用完就转纯利用。** 探测是有代价的测量，
            #: 边际信息量递减而代价不递减 —— 没有这条规则时，
            #: 控制器会开 23 个探测块、一个结论都没得出，
            #: 而最差一格的 P99 被探测本身推高 22.2%（阈值 15%）。
            if self.n_probes >= int(self.cfg["max_probes"]):
                self.converged = True
            else:
                #: 余量闸：系统不在 SLO 内就不做实验（理由见类文档）。
                #: 静默闸：刚结束的利用块里几乎没有排队 ⇒ 杠杆是惰性的，
                #: **连探测块都不用开**（省下「跑一个必然无信号的两侧比较」）。
                #: 这两道闸方向相反（一个防太忙、一个防太空），合起来才是
                #: 「只在**既能测、又该测**的区间做实验」。
                inc = self.obs.get(self.arm)
                q_now = _mean(inc)["queue"] if inc is not None else 0.0
                quiet = inc is None or q_now < self.q_min
                #: **趋势闸**：队列比上一轮还涨了超过 `growing_tol` ⇒
                #: 系统正在走向饱和。这时候扰动**最贵**：队列已经在成形，
                #: 任何参数变化都会被正在累积的积压放大成瞬态，
                #: 实测 `mistuned/overload_3x` 那一格探的是**更优**档位，
                #: 整轮 P99 却高了 22.2%。而且这时候的比较也最不可信。
                growing = (self._prev_block_q is not None
                           and q_now > self._prev_block_q
                           * (1.0 + float(self.cfg["growing_tol"])))
                self._prev_block_q = q_now
                if quiet:
                    self.n_skip_quiet += 1
                elif growing:
                    self.n_skip_growing += 1
                elif recent and p95 <= self.p95_ceiling:
                    ch = self._pick_challenger()
                    if ch is not None:
                        self._blk_kind = "probe"
                        self._challenger = ch
                        #: ⚠️ 这里**不清 `obs`** —— 利用块的样本是这一轮
                        #: A/B 的「A 侧」，清掉就没得比了。
                        self.obs.pop(ch, None)
                        self._blk_arm = ch
                        self._blk_left = self._period
                        self._active_arm = ch
                        self.n_probes += 1
                        self._switched = True
                        self._last_reason = (
                            f"probe(chunk={self.ladder[ch]},"
                            f"dir={self.dir:+d})")
                        return
        self._blk_kind = "exploit"
        self._challenger = None
        self.obs.clear()
        self._blk_arm = self.arm
        self._blk_left = self._period
        self._active_arm = self.arm

    def _pick_challenger(self) -> int | None:
        """挑下一个挑战者档位。撞到阶梯端点就掉头；两侧都撞到 ⇒ 收敛。"""
        ch = self._clamp(self.arm + self.dir)
        if ch == self.arm:
            self._rejected.add(self.dir)
            self.dir = -self.dir
            ch = self._clamp(self.arm + self.dir)
            if ch == self.arm:
                self.converged = True
                return None
        return ch

    def _adjudicate(self, recent: list[float], p95: float) -> None:
        """一个探测块结束：比较两侧均值，决定采纳、掉头、还是**弃权**。

        ⚠️ 弃权不是兜底，是**判据的前提检查**。两种前提，各自对应一个
        会真的触发的闸：

        1. **样本量相等**（`n_abstain_uneven`）。不齐时均值之差里混着
           「谁采得久」，那个比较是**不可判**的。
        2. **有争用**（`n_abstain_quiet`）。⚠️ 这一条是被实测逼出来的，
           而且是本项目最贵的一次教训：控制器的全部切换都发生在
           **前 770 步**（轻载、队列≈0），而 `prefill_chunk` 在无排队时
           **完全惰性** —— 两侧行为逐位相同（实测 `chunk=0` 与
           `chunk=1024` 的 P99 都是 3096.7277709588784，一位不差），
           于是「比较」比的是噪声。等系统真的 loaded（那时杠杆才有效），
           控制器早已靠噪声收敛在 1024 上，再也不动了。
           产物里看不出这件事：`n_probes=4`、`converged=True`、
           `n_switches=2` 全都「正常」。
           **没有排队就没有调度决策，没有调度决策就没有可测的差异。**

        改错的代价（在超载下把 P99 推高几十个百分点）远大于不动的代价，
        所以两条闸都取保守侧。
        """
        ch = self._challenger
        if ch is None:
            self.n_abstain_uneven += 1
            return
        ca, ia = self.obs.get(ch), self.obs.get(self.arm)
        if ca is None or ia is None:
            self.n_abstain_uneven += 1
            return
        if (ca["n"] != ia["n"] or ca["n"] <= 0
                or ca["p95n"] <= 0 or ia["p95n"] <= 0):
            self.n_abstain_uneven += 1
            return
        #: 静默闸：两侧都几乎没有排队 ⇒ 这个实验没有信息量。
        if min(_mean(ca)["queue"], _mean(ia)["queue"]) < self.q_min:
            self.n_abstain_quiet += 1
            return

        # ---- 配对证据 --------------------------------------------------
        #: `d < 0` 表示挑战者这一轮的 p95 更低。两侧是**时间相邻**的块，
        #: 所以负载的慢变趋势在相减时对消 —— 这正是当初把比较做错的原因。
        mi, mc = _mean(ia), _mean(ca)
        d = mc["p95"] - mi["p95"]
        key = (self.arm, self.dir)
        if key != self._ev_key:
            self._ev_key = key
            self._ev = []
        self._ev.append(d)
        n = len(self._ev)
        need = int(self.cfg["min_pairs"])
        if n < need:
            #: 证据不够 ⇒ **既不动也不掉头**，下一轮继续测同一个挑战者。
            #: 把「还没判」当成「否决」会让控制器永远学不到东西。
            return
        mean_d = sum(self._ev) / n
        thr = float(self.cfg["min_improve"]) * max(1e-9, mi["p95"])
        self._last_reason = ""
        verdict = self._verdict(mi, mc, mean_d, thr)
        if verdict == "wait":
            #: 证据不足或落在死区 ⇒ **既不动也不掉头**，继续攒证据。
            #: 把「还没判」当成「否决」会让控制器永远学不到东西。
            return
        if verdict == "adopt":
            self.switches.append({
                "step": self.step_i,
                "from_chunk": self.ladder[self.arm],
                "to_chunk": self.ladder[ch],
                "reason": (f"move(dir={self.dir:+d},"
                           f"配对差 {mean_d:+.0f}ms/{n}对 "
                           f"(阈值 ±{thr:.0f}),"
                           f"可行 {mi['feasible']:.2f}->{mc['feasible']:.2f},"
                           f"p95 {mi['p95']:.0f}->{mc['p95']:.0f}ms)"),
                "p95_ms": None if not recent else round(p95, 1),
                "queue_avg": (round(sum(self.queue) / len(self.queue), 2)
                              if self.queue else 0.0),
                "kv_util": (round(sum(self.kv_util) / len(self.kv_util), 3)
                            if self.kv_util else 0.0),
                "done_in_window": self._win_done,
            })
            self.arm = ch
            self._ev_key = None
            self._ev = []
            #: ⚠️ 换了现任档就要**清空否决记录**：那些否决是针对
            #: **上一个**现任档做出的，换了档之后不再成立。
            #: 不清空会出现**假收敛**：在档位 A 上否决了 +1，移动到 B，
            #: 在 B 上撞到阶梯端点又否决了 -1，于是「两侧都被否决」而停止探测
            #: —— 但 B 的另一侧从没试过。实测正是这样把控制器卡死在最差档上。
            self._rejected.clear()
        else:
            #: 证据一致地说明挑战者更差 ⇒ 这个方向没了，掉头重来。
            self._ev_key = None
            self._ev = []
            self._rejected.add(self.dir)
            self.dir = -self.dir
            if len(self._rejected) >= 2:
                #: 两侧都被否决 ⇒ 确认局部最优 ⇒ 转成纯利用。
                #: 没有这一步控制器会永远有 50% 的时间跑在次优档上，
                #: 而那会让它**比固定策略还差**（实测 +19.3%）。
                self.converged = True

    def _clamp(self, i: int) -> int:
        return max(0, min(len(self.ladder) - 1, i))

    def _verdict(self, mi: dict[str, float], mc: dict[str, float],
                 mean_d: float, thr: float) -> str:
        """把累积证据折成一个判决：`"adopt"` / `"reject"` / `"wait"`。

        ⚠️ **字典序，不做标量化**（本项目硬规矩：标量化只允许出现在
        搜索器内部，绝不上决策路径）。

        1. **可行性优先。** 这是硬约束，不是可以拿延迟去换的量。
           一个「P99 更低但已经出了 SLO」的档位**不是**可选项 ——
           加权求和会把它算成好点，于是控制器主动跑到 SLO 之外。
        2. 可行性分不出高下时，才比**配对的 p95 差**。

        ⚠️ `done`（每窗完成数）**只作为读数记录，不参与判决** ——
        这条是被实测逼出来的：第一版把吞吐当第一比较项，结果控制器在
        **饱和系统**里乱走。饱和时吞吐被服务率钉住，各档位之间几乎没有
        差异（实测 chunk 96 与 128 是 236.5 与 238.2，而每窗完成数的
        波动比这个差大得多），判决完全由噪声驱动；而 p95 在各档位之间
        有清晰差异（3989 vs 2965）。**在饱和系统里吞吐不是可用的比较量，
        延迟才是。**

        ⚠️ 这不违反「延迟不能当控制信号」那条教训。那条说的是
        **阈值规则**（「延迟超了就减批」）—— 那是把延迟当因果旋钮，
        方向会错。这里是拿延迟**比较两个已经跑过的档位**，
        是模型外的实测对比，方向由数据定，不由直觉定。
        """
        if not (math.isfinite(mi["p95"]) and math.isfinite(mc["p95"])):
            return "wait"
        if mc["feasible"] < mi["feasible"] - 1e-9:
            return "reject"
        if mc["feasible"] > mi["feasible"] + 1e-9:
            return "adopt"
        #: 死区（`min_improve`）：两个档位真的一样好时，没有死区就会来回切，
        #: 而「切换次数很多」在产物里看起来像是闭环很活跃 ——
        #: 一个很难看出来的坏结果。
        if mean_d <= -thr:
            return "adopt"
        if mean_d >= +thr:
            return "reject"
        return "wait"


class FixedController:
    """对照组：什么都不调（就是那条固定策略本身）。

    存在的意义是让对照实验**走同一条代码路径** —— 如果对照组走的是
    「不传 controller」的分支，那么两组之间除了「有没有自适应」
    还差着「有没有经过 controller 的参数字典」这一层，
    差异就不再干净了。
    """

    def __init__(self, base: Strategy) -> None:
        self.base = base

    def observe(self, info: dict[str, Any]) -> None:
        return None

    def current(self) -> dict[str, Any]:
        return {
            "batch_size": self.base.batch_size,
            "decode_batch": self.base.decode_batch,
            "prefill_chunk": self.base.prefill_chunk,
            "spec_depth": self.base.spec_depth,
            "draft_model": self.base.draft_model,
            "kv_budget_mb": self.base.kv_budget_mb,
            "admission_frac": 1.0,
            "_switched": False,
            "_reason": "",
        }


def compare(fixed_metrics: Any, adaptive_metrics: Any,
            switches: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """把「固定 vs 自适应」压成可读的对照读数。

    ⚠️ 三条读数**互不蕴含**，必须一起看：
    - `throughput_delta_pct`：自适应在稳态下的代价（可能为负）
    - `p99_delta_pct`：自适应对延迟的影响（**为负才是它该干的事**）
    - `n_switches`：闭环是否真的在动（为 0 ⇒ 这条闭环是死的，
      此时前两条的差异**不来自自适应**，而来自别的地方）

    第三点是关键：一个「一次都没切过」的自适应控制器，
    在产物里和前两条读数看起来完全正常 —— 但它其实什么也没做。
    """
    def pct(a: float, b: float) -> float | None:
        """相对变化（%）。分母为 0 或非有限时返回 `None`。

        ⚠️ 不用 `nan`：`nan` 不是合法 JSON，会流进 `out/adaptive.json`
        把序列化炸掉；而且 `nan` 在报告里显示成「nan」，
        读者无法区分它和「这个量本来就没有意义」。
        """
        if b == 0 or not math.isfinite(b) or not math.isfinite(a):
            return None
        return (a - b) / b * 100.0

    def _num(x: float) -> float | None:
        return x if math.isfinite(x) else None

    return {
        "fixed": {
            "throughput_tps": _num(fixed_metrics.throughput_tps),
            "p99_e2e_ms": _num(fixed_metrics.p99_e2e_ms),
            "vram_peak_mb": _num(fixed_metrics.vram_peak_mb),
        },
        "adaptive": {
            "throughput_tps": _num(adaptive_metrics.throughput_tps),
            "p99_e2e_ms": _num(adaptive_metrics.p99_e2e_ms),
            "vram_peak_mb": _num(adaptive_metrics.vram_peak_mb),
        },
        "throughput_delta_pct": pct(adaptive_metrics.throughput_tps,
                                    fixed_metrics.throughput_tps),
        "p99_delta_pct": pct(adaptive_metrics.p99_e2e_ms,
                             fixed_metrics.p99_e2e_ms),
        "n_switches": len(switches),
        "switches": switches[:64],
        "adaptive_wins_throughput": (adaptive_metrics.throughput_tps
                                     > fixed_metrics.throughput_tps),
        "adaptive_wins_p99": (adaptive_metrics.p99_e2e_ms
                              < fixed_metrics.p99_e2e_ms),
    }
