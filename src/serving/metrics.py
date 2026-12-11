"""指标：**全部从 `Trace` 导出，不许在别处另算一遍**。

⚠️ 这条规则是硬的。搜索器、报告、`explain`、可视化 —— 任何地方要一个数，
都调 `compute(trace, ...)`，不自己从 `outcomes` 里现算。
理由：一旦有两处算法，「报告里的 P99」和「搜索器用来排序的 P99」
就会在**某次重构后**悄悄分叉，而那种分叉在产物里看不出来
（两个数都"看起来合理"）。

⚠️ **warmup 口径统一**：排除前 `warmup_n` 个**到达**的请求后，
- 延迟分位数（TTFT / TPOT / E2E）只看非 warmup 请求
- 吞吐的**分母**是「第一个非 warmup 请求到达 → 最后一个非 warmup 请求完成」

两者用**同一个样本**。混用（比如吞吐用全程、延迟用稳态）会让
「P99 变好了但吞吐也变好了」这种自相矛盾的读数出现，
而报告里没法解释它。
"""

from __future__ import annotations

from typing import Any

from . import model as M
from . import workload as W
from .schema import (Metrics, Strategy, Trace, nearest_rank)

#: TPOT 需要至少 2 个 token 才有意义（1 个 token 没有「每 token 时间」）
_MIN_TOKENS_FOR_TPOT = 2


def compute(trace: Trace, strategy: Strategy, hw: M.HardwareSpec,
            dv: M.Derived, cfg: dict[str, Any],
            reqs: list[Any]) -> Metrics:
    """把一次模拟的 `Trace` 压成 `Metrics`。"""
    warmup_n = W.warmup_count(cfg)
    warmup_rids = {r.rid for r in reqs[:warmup_n]}
    arrival_of = {r.rid: r.arrival_s for r in reqs}

    done = [o for o in trace.outcomes
            if not o.rejected and o.finish_s is not None
            and o.rid not in warmup_rids]
    rejected = [o for o in trace.outcomes
                if o.rejected and o.rid not in warmup_rids]

    if done:
        first_arrival = min(arrival_of[o.rid] for o in done
                            if o.rid in arrival_of)
        last_finish = max(o.finish_s for o in done if o.finish_s is not None)
        window_s = max(1e-9, last_finish - first_arrival)
    else:
        window_s = max(1e-9, trace.makespan_s)

    # ⚠️ `o.ttft_s` 存的是**绝对模拟时间**（与 `finish_s` 同一口径），
    # 所以这里必须减去到达时间才能得到「首 token 延迟」。
    # 忘了减的话，产物里的 TTFT 会等于「首 token 出现在第几秒」——
    # 一个随着模拟时间单调增长的数。它看起来完全正常（正数、量级像毫秒），
    # 只有拿它和 e2e 对比才会发现矛盾（TTFT > e2e 是不可能的）。
    ttfts = [(o.ttft_s - arrival_of.get(o.rid, 0.0)) * 1000.0
             for o in done if o.ttft_s is not None]
    e2es = [((o.finish_s or 0.0) - arrival_of.get(o.rid, 0.0)) * 1000.0
            for o in done]
    tpots: list[float] = []
    for o in done:
        if o.output_tokens < _MIN_TOKENS_FOR_TPOT:
            continue
        if o.ttft_s is None or o.finish_s is None:
            continue
        span_ms = (o.finish_s - o.ttft_s) * 1000.0
        tpots.append(span_ms / (o.output_tokens - 1))

    total_out_tokens = sum(o.output_tokens for o in done)

    # GPU 忙碌率：按**时间**加权（不是按步数）—— 一步 idle 可能很长
    busy_s = sum(s.us for s in trace.steps if s.kind != "idle") * 1e-6
    busy_frac = min(1.0, busy_s / window_s) if window_s > 0 else 0.0

    n_steps_serving = sum(1 for s in trace.steps if s.kind != "idle")
    mean_batch = (sum(s.batch for s in trace.steps if s.kind != "idle")
                  / n_steps_serving) if n_steps_serving else 0.0

    kv_peak_mb = trace.kv_peak_tokens * dv.kv_bytes_per_token / 1e6

    return Metrics(
        n_done=len(done),
        n_rejected=len(rejected),
        throughput_rps=len(done) / window_s,
        throughput_tps=total_out_tokens / window_s,
        p50_ttft_ms=nearest_rank(ttfts, 0.50),
        p99_ttft_ms=nearest_rank(ttfts, 0.99),
        p99_tpot_ms=nearest_rank(tpots, 0.99),
        p99_e2e_ms=nearest_rank(e2es, 0.99),
        vram_peak_mb=trace.vram_peak_bytes / 1e6,
        kv_peak_mb=kv_peak_mb,
        kv_budget_mb=float(strategy.kv_budget_mb),
        gpu_busy_frac=busy_frac,
        mean_batch=mean_batch,
        n_kv_blocked=trace.n_admission_blocked,
        n_decode_stalled=trace.n_decode_stalled,
        n_overflow=trace.n_overflow,
    )


def explain_metrics(m: Metrics) -> list[tuple[str, str]]:
    """`(名字, 说明)` —— 报告与 `explain` 共用，保证两处口径一致。"""
    return [
        ("throughput_rps", "每秒完成的请求数（稳态窗口）"),
        ("throughput_tps", "每秒产出的 token 数（稳态窗口）"),
        ("p50_ttft_ms", "首 token 延迟中位数"),
        ("p99_ttft_ms", "首 token 延迟 P99（nearest-rank）"),
        ("p99_tpot_ms", "每 token 时间 P99，仅统计 ≥2 token 的请求"),
        ("p99_e2e_ms", "端到端延迟 P99 —— **约束轴的来源**"),
        ("vram_peak_mb", "显存峰值 —— **约束轴的来源**"),
        ("kv_peak_mb", "KV 峰值占用"),
        ("kv_budget_mb", "该策略声明的 KV 预算"),
        ("gpu_busy_frac", "按时间加权的忙碌率（idle 步不计）"),
        ("mean_batch", "平均批大小（只统计非 idle 步）"),
        ("n_kv_blocked", "准入被 KV 预算挡住的次数"),
        ("n_decode_stalled", "decode 因 KV 满被跳过的次数（保险丝，正常恒为 0）"),
        ("n_overflow", "因单条请求就装不下而被永久拒绝的请求数"),
        ("n_done", "完成请求数（已排除 warmup）"),
        ("n_rejected", "被拒绝请求数（= 超时丢弃 + 装不下）"),
    ]
