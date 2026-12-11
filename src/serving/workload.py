"""工作负载：请求流生成。

⚠️ **本模块最重要的一条规则：种子只由 workload 参数派生，策略参数一个都不许进来。**

理由是硬性的：搜索器要比较几十上百条策略，如果种子跟策略有关，
那么两条策略看到的**不是同一条请求流** —— 它们的 P99 差异里既有
「调度更好」也有「运气更好」，而这两者**无法分离**。
`L5-modeloptimizationfactory` 踩过同款坑（改一个不相干的参数会连带
改掉上游抽样），那边的编号是 239。

所以：`workload_seed(cfg)` 只读 `cfg["seed"]` 与 `cfg["workload"]`，
连 `cfg["deployment"]` 都不读。换模型、换硬件、换策略 ——
请求流**逐位相同**。这条由 `invariants.py` 里的一条对抗用例盯着。

⚠️ 正态分布**自己实现**（Box-Muller），不用 `random.gauss`：
后者内部有缓存状态（一次调用可能消耗两个 `random()`），
于是「多抽一个数」会改变后续所有样本 —— 而调用顺序在重构时很容易变。
Box-Muller 每次固定消耗两个 `random()`，行为可预测。
"""

from __future__ import annotations

import math
from typing import Any

from .rng import Rng, derive_seed, fingerprint
from .schema import Request


def workload_seed(cfg: dict[str, Any]) -> int:
    """请求流种子。**只读 `seed` 与 `workload`。**

    这一行是「所有策略面对同一条请求流」这条性质的**唯一**保证点。
    加一个 `cfg["deployment"]` 进去，整条可比性就没了。
    """
    w = cfg["workload"]
    return derive_seed(
        "workload",
        cfg["seed"],
        w["n_requests"],
        w["arrival_rate"],
        w["prompt_len"]["mu"], w["prompt_len"]["sigma"],
        w["prompt_len"]["min"], w["prompt_len"]["max"],
        w["output_len"]["mu"], w["output_len"]["sigma"],
        w["output_len"]["min"], w["output_len"]["max"],
        sorted(w["priority_mix"].items()),
    )


def _normal(rng: Rng) -> float:
    """标准正态，Box-Muller。每次固定消耗两个 `random()`。"""
    u1 = max(1e-12, rng.random())
    u2 = rng.random()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _lognormal(rng: Rng, spec: dict[str, Any]) -> int:
    """对数正态取样并夹到 `[min, max]`。

    ⚠️ 用**夹取**而不是重采样：重采样在 `mu` 远离 `max` 时会消耗不确定
    次数的 `random()`，于是样本数一变，后续所有请求都跟着变。
    夹取虽然把分布尾巴截断了（这是偏差，会写进报告），但它是确定的。
    """
    value = math.exp(float(spec["mu"]) + float(spec["sigma"]) * _normal(rng))
    return int(max(int(spec["min"]), min(int(spec["max"]), round(value))))


def generate(cfg: dict[str, Any]) -> list[Request]:
    """生成请求流。返回按 `(arrival_s, rid)` 排序的列表。

    ⚠️ 排序键里带 `rid`：到达时间理论上不会撞（连续分布），
    但一旦撞了（比如把 `arrival_rate` 调得极高导致浮点舍入），
    排序就会落到生成顺序上 —— 而生成顺序是实现细节。
    """
    w = cfg["workload"]
    rng = Rng(workload_seed(cfg))
    n = int(w["n_requests"])
    rate = float(w["arrival_rate"])
    mix = {int(k): float(v) for k, v in w["priority_mix"].items()}

    reqs: list[Request] = []
    t = 0.0
    for i in range(n):
        t += rng.expovariate(rate)
        if not math.isfinite(t):
            t = float(i)  # rate 退化时的兜底（见 rng.expovariate 的说明）
        reqs.append(Request(
            rid=f"r{i:05d}",
            arrival_s=t,
            prompt_len=_lognormal(rng, w["prompt_len"]),
            output_len=_lognormal(rng, w["output_len"]),
            priority=int(rng.weighted_choice(list(mix.keys()), list(mix.values()))),
        ))
    reqs.sort(key=lambda r: (r.arrival_s, r.rid))
    return reqs


def warmup_count(cfg: dict[str, Any]) -> int:
    """前多少个**到达**的请求不计入指标（稳态预热）。"""
    return int(int(cfg["workload"]["n_requests"]) * float(cfg["workload"]["warmup_frac"]))


def burstify(reqs: list[Request], factor: float,
             start_frac: float = 0.35, end_frac: float = 0.65
             ) -> list[Request]:
    """把**中间一段**的到达时间压缩 `factor` 倍，制造一次突发。

    ⚠️ 只改**到达时间**，请求本身（`rid` / `prompt_len` / `output_len` /
    `priority`）逐位不变。这是刻意的：对照实验要回答的是
    「同一批请求、同一条时间轴上的扰动，自适应控制器能不能应付」——
    如果连请求集都换了，差异里就混进了「这次运气不同」。
    所以突发场景与稳态场景**共用同一批请求**，只是把它们的到达挤在一起。

    ⚠️ 返回的列表**重新按到达时间排序**。模拟器按 `sim.idx` 单向前进，
    它假设列表已排序；不排序的话突发段的请求会被当成「还没到」，
    整个突发就消失了 —— 而且模拟**不会报错**，只会给出一个平稳的读数。
    """
    if not reqs or factor <= 1.0:
        return list(reqs)
    t0 = reqs[0].arrival_s
    span = reqs[-1].arrival_s - t0
    if span <= 0:
        return list(reqs)
    lo = t0 + start_frac * span
    hi = t0 + end_frac * span
    out: list[Request] = []
    for r in reqs:
        if lo <= r.arrival_s <= hi:
            out.append(Request(
                rid=r.rid, arrival_s=lo + (r.arrival_s - lo) / factor,
                prompt_len=r.prompt_len, output_len=r.output_len,
                priority=r.priority,
            ))
        else:
            out.append(r)
    out.sort(key=lambda r: (r.arrival_s, r.rid))
    return out


def regime_shift(reqs: list[Request], back_factor: float,
                 switch_frac: float = 0.5) -> list[Request]:
    """把**尾段**的到达时间压缩 `back_factor` 倍 —— 制造一次**持续超载**。

    ⚠️ 它与 `burstify` 的区别是这个函数存在的**唯一理由**：

    | | 压哪一段 | 之后 | 队列形状 | 名字 |
    | --- | --- | --- | --- | --- |
    | `burstify` | 中间一段 | **回到原速率** | 先涨后落 | 瞬时突发 |
    | `regime_shift` | 尾段 | **没有之后** | 单调涨到结束 | 持续超载 |

    为什么非要区分？因为自适应控制器对这两者的**正确反应是相反的**：

    - 瞬时突发 ⇒ 应该「忍」。队列会自己落下来，此时加批只是白花显存。
    - 持续超载 ⇒ 必须「动」。没有「等它过去」这回事，不动只会更糟。

    一个只看「队列有多长」的控制器分不清这两者 —— 队列在两种情况下
    都很长。区分它们需要的是**队列趋势**（还在涨，还是已经在落），
    而这两个场景就是用来把趋势逻辑逼出来的。

    ⚠️ 压缩尾段意味着整条流的**总时长会缩短**（`back_factor=3` 时
    尾段只占原来 1/3 的时间），于是尾段的**到达率**变成原来的
    `back_factor` 倍。这是对的：要的就是「后半段真的挤」。

    ⚠️ 与 `burstify` 同一条纪律：**只改到达时间**，
    `rid` / `prompt_len` / `output_len` / `priority` 逐位不变，
    返回列表按 `(arrival_s, rid)` 重排（理由见 `burstify` 的说明）。
    """
    if not reqs or back_factor <= 1.0:
        return list(reqs)
    t0 = reqs[0].arrival_s
    span = reqs[-1].arrival_s - t0
    if span <= 0:
        return list(reqs)
    t_switch = t0 + float(switch_frac) * span
    out: list[Request] = []
    for r in reqs:
        a = (t_switch + (r.arrival_s - t_switch) / back_factor
             if r.arrival_s > t_switch else r.arrival_s)
        out.append(Request(rid=r.rid, arrival_s=a, prompt_len=r.prompt_len,
                           output_len=r.output_len, priority=r.priority))
    out.sort(key=lambda r: (r.arrival_s, r.rid))
    return out


def summarize(cfg: dict[str, Any], reqs: list[Request]) -> dict[str, Any]:
    """工作负载摘要 —— 落盘用。**不落全部请求**（那是几千行）。

    ⚠️ `fingerprint` 必须落盘：它是「所有策略面对同一条请求流」的
    **可核对证据**。没有它，这句话只是一个声明。
    """
    if not reqs:
        return {"n": 0, "seed": workload_seed(cfg), "fingerprint": fingerprint([])}
    prompts = sorted(r.prompt_len for r in reqs)
    outputs = sorted(r.output_len for r in reqs)
    arrivals = [r.arrival_s for r in reqs]
    prio_hist: dict[str, int] = {}
    for r in reqs:
        prio_hist[str(r.priority)] = prio_hist.get(str(r.priority), 0) + 1

    def q(xs: list[int], p: float) -> float:
        idx = max(0, min(len(xs) - 1, math.ceil(p * len(xs)) - 1))
        return float(xs[idx])

    total_tokens = sum(r.prompt_len + r.output_len for r in reqs)
    span = arrivals[-1] - arrivals[0] if len(arrivals) > 1 else 0.0
    return {
        "n": len(reqs),
        "seed": workload_seed(cfg),
        "fingerprint": fingerprint([r.to_dict() for r in reqs]),
        "arrival_rate": float(cfg["workload"]["arrival_rate"]),
        "span_s": span,
        "warmup_n": warmup_count(cfg),
        "prompt_len": {
            "min": prompts[0], "p50": q(prompts, 0.5),
            "p95": q(prompts, 0.95), "max": prompts[-1],
            "mean": sum(prompts) / len(prompts),
        },
        "output_len": {
            "min": outputs[0], "p50": q(outputs, 0.5),
            "p95": q(outputs, 0.95), "max": outputs[-1],
            "mean": sum(outputs) / len(outputs),
        },
        "priority_hist": prio_hist,
        "total_tokens": total_tokens,
        "offered_load_rps": len(reqs) / span if span > 0 else float("inf"),
    }
