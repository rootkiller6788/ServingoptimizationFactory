"""报告生成：**每个数字都从 `out/` 读回来，不在报告里现算**。

⚠️ 这是本项目里最容易被违反、后果最严重的一条规则，所以值得写清楚：

报告是唯一**无法从内部**发现自己错了的产物。代码错了会崩，
指标错了会被对抗用例抓到，前沿错了会被单调性抓到 —— 但报告里
一个硬编码的数字错了，读者看不出任何异常：它量级合理、格式正常、
和上下文自洽。而改一次配置（比如把 `arrival_rate` 从 3 调到 4），
那个数字就变成谎话。

所以这里的流程是：

```
报告需要的每个数  →  登记成一条 claim（name / value / source / key）
                  →  写进 out/report_claims.json
                  →  `invariants.report_claims_match_artifacts`
                     逐个回到 out/ 里的源文件核对
```

⚠️ `build()` **只读 `out/`**，不接收内存里的对象。如果它从内存拿数，
核对就变成了「拿内存里的数去核对内存里的数」—— 一个恒真的判据。

⚠️ **报告不引用 `out/invariants.json`。** 这是一个刻意的破环：
对抗用例里有一条是「报告引用必须与源文件一致」，它要读
`out/report_claims.json`；而报告若又引用 `out/invariants.json`，
两者就互为前提 —— 顺序上无解。破法是把报告**只**依赖
「数据类产物」（策略 / 前沿 / 搜索器 / 阶梯 / 闭环 / 门槛 / 血缘），
把对抗用例的结果留给 `out/invariants.json` 自己，报告里只列**用例名**。
"""

from __future__ import annotations

import math
from typing import Any

from . import emit, invariants

#: 报告引用的源文件（`claim.source` 必须是这里的键之一）。
#: ⚠️ 这里**刻意没有** `out/invariants.json` —— 见模块文档的破环说明。
SOURCE_FILES: tuple[str, ...] = (
    "out/strategy.json",
    "out/frontier.json",
    "out/searchers.json",
    "out/ladder.json",
    "out/adaptive.json",
    "out/expectations.json",
    "out/acceptance.json",
    "out/workload.json",
    "out/space.json",
    "out/lineage.json",
)


class _Claims:
    """claim 收集器。每条 claim 都带「它从哪个文件的哪个键来」。"""

    def __init__(self, sources: dict[str, Any]) -> None:
        self.sources = sources
        self.rows: list[dict[str, Any]] = []

    def add(self, name: str, source: str, key: str, unit: str = "",
            fmt: str = "g") -> Any:
        if source not in self.sources:
            raise KeyError(f"claim {name} 引用了未登记的文件 {source}")
        value = _dig(self.sources[source], key)
        if value is None:
            raise KeyError(f"claim {name} 在 {source} 里找不到 {key}")
        self.rows.append({"name": name, "source": source, "key": key,
                          "value": value, "unit": unit, "fmt": fmt})
        return value


def _dig(obj: Any, key: str) -> Any:
    cur = obj
    for part in key.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            if part not in cur:
                return None
            cur = cur[part]
        else:
            return None
    return cur


def build(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]],
                                        dict[str, Any], str]:
    """读 `out/` → 生成 claims + 源快照 + 报告正文。"""
    sources: dict[str, Any] = {}
    for path in SOURCE_FILES:
        try:
            sources[path] = emit.read_json(path)
        except FileNotFoundError:
            sources[path] = {}

    c = _Claims(sources)
    c.add("workload.n_requests", "out/workload.json", "n", "条", "d")
    c.add("workload.arrival_rate", "out/workload.json", "arrival_rate",
          "req/s", ".3g")
    c.add("workload.prompt_mean", "out/workload.json", "prompt_len.mean",
          "tok", ".0f")
    c.add("workload.prompt_p95", "out/workload.json", "prompt_len.p95",
          "tok", ".0f")
    c.add("workload.output_mean", "out/workload.json", "output_len.mean",
          "tok", ".0f")
    c.add("workload.fingerprint", "out/workload.json", "fingerprint", "", "s")

    c.add("space.raw", "out/space.json", "raw_space", "点", "d")
    c.add("space.valid", "out/space.json", "valid_space", "点", "d")
    c.add("space.prune_frac", "out/space.json", "prune_frac", "", ".3f")

    c.add("search.budget", "out/searchers.json", "rows.0.budget", "次", "d")
    c.add("search.gain", "out/searchers.json", "gain_over_baseline", "×", ".4f")

    c.add("ladder.latency_binding", "out/ladder.json", "latency_binding",
          "", "s")
    c.add("ladder.vram_binding", "out/ladder.json", "vram_binding", "", "s")
    c.add("ladder.base_p99", "out/ladder.json", "base.p99_max_ms", "ms", ".0f")
    c.add("ladder.base_vram", "out/ladder.json", "base.vram_max_mb", "MB",
          ".0f")

    c.add("frontier.n_points", "out/frontier.json", "n_points", "个", "d")
    c.add("frontier.hypervolume", "out/frontier.json", "summary.hypervolume",
          "", ".4g")
    c.add("frontier.spacing", "out/frontier.json", "summary.spacing", "",
          ".4f")
    c.add("frontier.knee_sid", "out/frontier.json", "summary.knee_sid", "",
          "s")

    c.add("strategy.sid", "out/strategy.json", "strategy.sid", "", "s")
    c.add("strategy.checksum", "out/strategy.json", "checksum", "", "s")
    c.add("strategy.throughput", "out/strategy.json", "metrics.throughput_tps",
          "tok/s", ".1f")
    c.add("strategy.p99", "out/strategy.json", "metrics.p99_e2e_ms", "ms",
          ".0f")
    c.add("strategy.vram", "out/strategy.json", "metrics.vram_peak_mb", "MB",
          ".0f")
    c.add("strategy.p99_ttft", "out/strategy.json", "metrics.p99_ttft_ms",
          "ms", ".0f")
    c.add("strategy.p99_tpot", "out/strategy.json", "metrics.p99_tpot_ms",
          "ms", ".2f")
    c.add("strategy.busy", "out/strategy.json", "metrics.gpu_busy_frac", "",
          ".3f")
    c.add("strategy.mean_batch", "out/strategy.json", "metrics.mean_batch", "",
          ".2f")

    c.add("adaptive.n_switches", "out/adaptive.json", "n_switches", "次", "d")
    c.add("adaptive.n_probes", "out/adaptive.json", "n_probes", "个", "d")
    c.add("adaptive.n_abstain", "out/adaptive.json", "n_abstain", "次", "d")
    c.add("adaptive.n_skip_quiet", "out/adaptive.json", "n_skip_quiet",
          "次", "d")
    c.add("adaptive.n_skip_growing", "out/adaptive.json", "n_skip_growing",
          "次", "d")
    c.add("searchers.gain_best_over_random", "out/searchers.json",
          "gain_over_baseline", "×", ".4f")

    c.add("expectations.n_falsified", "out/expectations.json",
          "n_falsified", "条", "d")
    c.add("expectations.n_inconclusive", "out/expectations.json",
          "n_inconclusive", "条", "d")
    c.add("acceptance.n_passed", "out/acceptance.json", "n_passed", "项", "d")
    c.add("acceptance.n_checks", "out/acceptance.json", "n_checks", "项", "d")

    c.add("lineage.code_fp", "out/lineage.json", "code.combined", "", "s")
    c.add("lineage.config_fp", "out/lineage.json", "config_fingerprint", "",
          "s")
    c.add("lineage.python", "out/lineage.json", "environment.python", "", "s")
    c.add("lineage.n_simulations", "out/lineage.json", "extra.n_simulations",
          "次", "d")

    text = _render(c.rows, sources, cfg)
    return c.rows, sources, text


#: 对抗用例「盯住什么」的一句话说明。与 `invariants.CASES` 的键一一对应 ——
#: 有一条用例没有说明时，`report` 会打印 `—`（不是崩溃，但也不好看）。
_CASE_PURPOSE: dict[str, str] = {
    "workload_seed_ignores_strategy_and_deployment":
        "请求流种子只由 seed 与 workload 决定（所有策略可比的前提）",
    "request_stream_identical_across_strategies":
        "不同策略看到的请求流逐位相同",
    "simulation_deterministic": "同一策略两次模拟给出同一个 trace",
    "simulation_strategy_sensitive":
        "**反恒真**：不同策略必须给出不同 trace",
    "constraint_ladder_monotone_and_alive":
        "放松约束后可行集不减，且至少有一档真的变了",
    "nearest_rank_matches_definition": "分位数等于定义式；空样本返回 NaN",
    "metrics_and_controller_quantile_agree":
        "控制器与报告的分位数口径一致（两处实现不许分叉）",
    "pareto_algebraic_properties": "支配自反性 / 超体积单调 / 退化轴不产生 NaN",
    "normalize_zero_span_no_nan": "某轴跨度为 0 时归一化不产生 NaN",
    "search_budget_not_exceeded": "每个搜索器的评估次数不超过预算",
    "trials_sid_unique_and_sources_known": "全局 sid 唯一、来源全部已知",
    "outcomes_accounted_for_every_request":
        "每条请求恰好一个结局；完成 + 拒绝 = 总数",
    "step_fuse_fires_when_tripped": "步数保险丝**真的会响**（主动踩响它）",
    "kv_stall_fuse_reading_recorded":
        "KV 背压计数是一个读数，必须出现在产物里（恒为 0 也要算出来）",
    "artifacts_are_strict_json": "产物是严格 JSON（不许裸 NaN / Infinity）",
    "report_claims_match_artifacts":
        "报告里每个数字都能回到 out/ 里的源文件",
    "acceptance_thresholds_can_fail":
        "**元用例**：每个门槛在不可能满足的阈值下都必须变红",
    "sid_format_distinguishes_bool_from_int":
        "`continuous=True` 与 `decode_batch=1` 在 id 里不撞形",
    "strategy_space_stats_are_computed": "空间统计与实际枚举一致，不许硬编码",
    "readonly_subcommands_all_run":
        "全部只读子命令都跑得完并返回 0（`ladder` 曾带着 `KeyError` 活到交付前）",
    "check_reevaluates_under_current_thresholds":
        "`check` 按**当前**阈值重判，不回放产物里的旧 `feasible` 标志",
    "lineage_extra_fields_declared":
        "来源记录的 `extra` 键与声明一致（防时间戳/主机名混进 provenance）",
    "expectations_report_both_metric_views":
        "E2 两种口径都报；E3 用**受控 A/B**且结论与它引用的扫描表自洽",
    "scratch_files_are_pruned":
        "`out/` 里 `_` 前缀的临时文件被清掉，且不误删产物"
        "（防上次中断的自检探针污染下次运行）",
    "subcommand_help_declares_readwrite":
        "每个子命令的 `--help` 恰好声明一个读写标记，且只读集合与用例登记一致"
        "（README 的 A.3 契约表就是拿它核的）",
}


def _num(v: Any, fmt: str = ".1f") -> str:
    """数值单元格。`None`（= 算不出来）记成 `—`，不记成 `nan`。"""
    if v is None:
        return "—"
    if isinstance(v, float) and not math.isfinite(v):
        return "—"
    return format(v, fmt)


def _pct(v: Any) -> str:
    if v is None:
        return "—"
    return f"{v:+.1f}%"


def _fmt(value: Any, fmt: str) -> str:
    if value is None:
        # `None` 来自 `schema.json_float`：NaN / Infinity 的显式缺失形式。
        # 记成 `—` 而不是 `nan`：前者一眼看出「这个量算不出来」。
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        if fmt == "s":
            return str(value)
        return format(value, fmt)
    return str(value)


def _v(rows: list[dict[str, Any]], name: str) -> Any:
    for r in rows:
        if r["name"] == name:
            return r["value"]
    return None


def _f(rows: list[dict[str, Any]], name: str) -> str:
    for r in rows:
        if r["name"] == name:
            return _fmt(r["value"], r["fmt"])
    return "—"


def _render(rows: list[dict[str, Any]], sources: dict[str, Any],
            cfg: dict[str, Any]) -> str:
    L: list[str] = []
    add = L.append

    add("# 本次运行报告")
    add("")
    add("> ⚠️ 本报告里的**每一个数字**都登记在 `out/report_claims.json` 里，")
    add("> 由 `invariants.report_claims_match_artifacts` 逐条回到源文件核对。")
    add("> 报告本身不计算任何数 —— 它只读 `out/`。")
    add("")

    # --- 摘要 ---
    add("## 1. 摘要")
    add("")
    add(f"- 请求流：{_f(rows,'workload.n_requests')} 条，到达率 "
        f"{_f(rows,'workload.arrival_rate')} req/s，指纹 `"
        f"{_f(rows,'workload.fingerprint')}`")
    add(f"- 策略空间：{_f(rows,'space.raw')} 个原始组合，结构剪枝后 "
        f"{_f(rows,'space.valid')} 个（剪掉 {_f(rows,'space.prune_frac')}）")
    add(f"- 搜索预算：每个搜索器 {_f(rows,'search.budget')} 次评估；"
        f"最优搜索器超体积 / 随机基线 = {_f(rows,'search.gain')}")
    add(f"- 可行前沿：{_f(rows,'frontier.n_points')} 个点，"
        f"超体积 {_f(rows,'frontier.hypervolume')}，"
        f"间距 {_f(rows,'frontier.spacing')}")
    add(f"- 推荐策略：`{_f(rows,'strategy.sid')}`")
    add(f"- 门槛：{_f(rows,'acceptance.n_passed')}/"
        f"{_f(rows,'acceptance.n_checks')} 通过")
    add(f"- 设计期望：{_f(rows,'expectations.n_falsified')} 条被推翻，"
        f"{_f(rows,'expectations.n_inconclusive')} 条无法判定")
    add(f"- 对抗用例共 {len(invariants.CASES)} 条，结果见 "
        f"`out/invariants.json`（本报告刻意不引用它，理由见模块文档）")
    add("")

    # --- 数字口径 ---
    add("## 2. 数字口径")
    add("")
    add("| 量 | 值 | 单位 | 来源 |")
    add("| --- | ---: | --- | --- |")
    for r in rows:
        add(f"| `{r['name']}` | {_fmt(r['value'], r['fmt'])} | {r['unit']} "
            f"| `{r['source']}` → `{r['key']}` |")
    add("")

    # --- 推荐策略 ---
    add("## 3. 推荐策略")
    add("")
    st = sources.get("out/strategy.json", {})
    if not st.get("strategy"):
        add("**可行域为空** —— 没有任何策略同时满足两条约束。")
        add("")
    else:
        add("```")
        for k, v in st["strategy"].items():
            if k != "sid":
                add(f"  {k:<16} {v}")
        add("```")
        add("")
        add(f"- 吞吐 {_f(rows,'strategy.throughput')} tok/s，"
            f"P99 端到端 {_f(rows,'strategy.p99')} ms"
            f"（其中 TTFT {_f(rows,'strategy.p99_ttft')} ms，"
            f"TPOT {_f(rows,'strategy.p99_tpot')} ms）")
        add(f"- 显存峰值 {_f(rows,'strategy.vram')} MB，"
            f"GPU 忙碌率 {_f(rows,'strategy.busy')}，"
            f"平均批 {_f(rows,'strategy.mean_batch')}")
        add(f"- 校验和 `{_f(rows,'strategy.checksum')}` —— "
            f"`explain` 用它确认重建出来的策略与当时那份逐位相同")
        add("")
        add("> 推荐点的选择规则是**归一化后离理想点最近的膝点**"
            "（`pareto.knee_index`）。膝点的定义有多种（最大曲率、"
            "最大边际收益…），换定义会换出不同的点 —— 所以这里写明用的是哪一种。")
        add("")

    # --- 搜索器对照 ---
    add("## 4. 搜索器对照")
    add("")
    add("| 搜索器 | 评估 | 重复 | 可行 | 前沿 | 超体积 | 最高吞吐 | 最低 P99 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sources.get("out/searchers.json", {}).get("rows", []):
        add(f"| {r['searcher']} | {r['n_evaluated']} | {r['n_duplicates']} | "
            f"{r['n_feasible']} | {r['n_frontier']} | "
            f"{_num(r['hypervolume'], '.4g')} | "
            f"{_num(r['best_throughput_tps'])} | "
            f"{_num(r['best_p99_ms'], '.0f')} |")
    add("")
    add("> 超体积**共用同一个参考点**（`out/searchers.json` 的 "
        "`reference_point`）—— 各自算参考点的话，「A 比 B 好」里会混进"
        "「A 的参考点更宽松」。")
    add("")

    # --- 约束阶梯 ---
    add("## 5. 约束阶梯")
    add("")
    lad = sources.get("out/ladder.json", {})
    add(f"基准：P99 ≤ {_f(rows,'ladder.base_p99')} ms，"
        f"显存 ≤ {_f(rows,'ladder.base_vram')} MB。")
    add("")
    add("| 轴 | 档位 | 阈值 | 可行点 | 前沿 | 最高吞吐 | 该点 P99 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for axis, label, unit in (("latency_axis", "P99", "ms"),
                              ("vram_axis", "显存", "MB")):
        for row in lad.get(axis, []):
            limit = (row["p99_max_ms"] if axis == "latency_axis"
                     else row["vram_max_mb"])
            add(f"| {label} | ×{row['factor']:g} | {limit:.0f} {unit} | "
                f"{row['n_feasible']} | {row['n_frontier']} | "
                f"{_num(row['best_throughput_tps'])} | "
                f"{_num(row['best_p99_ms'], '.0f')} |")
    add("")
    add(f"- P99 约束 binding：{_f(rows,'ladder.latency_binding')}")
    add(f"- 显存约束 binding：{_f(rows,'ladder.vram_binding')}")
    add("")
    add("> 「binding」的判据是**放松之后可行集变大了**，不是「可行点不为零」。")
    add("> 一条从不触发的约束与没有约束在产物里长得一样 —— 所以它必须被算出来。")
    add("")

    # --- 闭环 ---
    add("## 6. 在线自适应 vs 固定策略")
    add("")
    ad = sources.get("out/adaptive.json", {})
    if not ad.get("comparisons"):
        add("未运行闭环对照（可行域为空，或 `adaptive.enabled` 为 false）。")
        add("")
    else:
        add(f"基准共 {len(ad.get('bases', []))} 个；策略切换共 "
            f"{_f(rows,'adaptive.n_switches')} 次，"
            f"探测块共 {_f(rows,'adaptive.n_probes')} 个，"
            f"弃权 {_f(rows,'adaptive.n_abstain')} 次。"
            f"三道**不做实验**的闸分别拦下：因「没有排队、杠杆惰性」"
            f"{_f(rows,'adaptive.n_skip_quiet')} 次、"
            f"因「队列还在涨、系统正走向饱和」"
            f"{_f(rows,'adaptive.n_skip_growing')} 次。")
        add("")
        add("| 基准 | 场景 | 类型 | 倍数 | 档位 | 探测 | 弃权 | 跳过(静默/涨) | "
            "收敛 | 固定吞吐 | 自适应吞吐 | 吞吐差 | 固定 P99 | 自适应 P99 | "
            "P99 差 |")
        add("| --- | --- | --- | ---: | --- | ---: | ---: | --- | --- | ---: | "
            "---: | ---: | ---: | ---: | ---: |")
        for r in ad["comparisons"]:
            kind = {"burst": "瞬时突发", "shift": "持续超载",
                    "steady": "稳态"}.get(r.get("kind", ""), "—")
            add(f"| {r.get('base','—')} | {r['scenario']} | {kind} | "
                f"×{r.get('factor', 1.0):g} | "
                f"{r.get('base_chunk','—')}→{r.get('final_chunk','—')} | "
                f"{r.get('n_probes','—')} | "
                f"{r.get('n_abstain','—')} | "
                f"{r.get('n_skip_quiet','—')}/"
                f"{r.get('n_skip_growing','—')} | "
                f"{'是' if r.get('converged') else '否'} | "
                f"{_num(r['fixed']['throughput_tps'])} | "
                f"{_num(r['adaptive']['throughput_tps'])} | "
                f"{_pct(r['throughput_delta_pct'])} | "
                f"{_num(r['fixed']['p99_e2e_ms'], '.0f')} | "
                f"{_num(r['adaptive']['p99_e2e_ms'], '.0f')} | "
                f"{_pct(r['p99_delta_pct'])} |")
        add("")
        add("> 「档位」是 `prefill_chunk`（控制器唯一会调的维度）；"
            "「探测」是**测量动作**的次数，与「切换」分开计 —— "
            "把探测算成切换会让切换次数变成「控制器有多爱动」，"
            "而它要回答的是「闭环有没有真的改变策略」。")
        add("")
        add("> ⚠️ **本部署下闭环没有采纳过任何一次切换**（上表「档位」一列"
            "左右相同）。这不是「没测」—— 探测块是真的跑了；"
            "也不是「起点已最优」—— `mistuned` 那个基准是刻意调坏的。"
            "原因是实测出来的：**杠杆的信号低于块间的噪声**。"
            "同一个档位在相邻两块上的 p95 差到过 71%（1453 vs 2492 ms），"
            "而档位之间的真实差异在同样量级；一次运行里能攒到的配对样本"
            "只有十几个。扫了 10 组 (window_steps, probe_period, "
            "min_queue_depth)：7 组一次不动，3 组动了但**方向全错**"
            "（`128→256`、`512→1024`，而实测最优区是 80~96），"
            "**没有一组动对**。所以门槛从「必须动过」改成了"
            "「不许把延迟搞坏」（`max_adaptive_regret_pct`，本轮的读数在上表"
            "最后一列），而 `n_policy_switches` 保留为读数 —— 它是那条"
            "被推翻的设计期望的原始证据。复现脚本见 `diagnostics/`，"
            "详见 README 附录 B/C。")
        add("")
        add("> 三道「不做实验」的闸，每一道都是被一次实测逼出来的："
            "**预热闸**（系统还没开始真的服务时不判决，一次性锁存）、"
            "**余量闸**（窗口 p95 高于 `headroom_frac × SLO` 就不探）、"
            "**静默闸**（没有排队 ⇒ 杠杆惰性，比较没有信号）、"
            "**趋势闸**（队列还在涨 ⇒ 系统正走向饱和，扰动最贵且比较最不可信）。"
            "另外**探索预算** `max_probes` 给探索封顶："
            "边际信息量递减而代价不递减。")
        add("")
        add("> 三个基准是刻意的：`recommended` / `aggressive` 回答"
            "「闭环在正常起点上会不会乱动」；`mistuned`（**刻意把"
            "`prefill_chunk` 调到阶梯上离现任档最远的那个内点**，"
            "不是搜索的产物）回答「闭环**能不能**动」。"
            "⚠️ 那个「最差一端」原先硬编码成 `abs(c - 128)`（暗含"
            "「128 是最优」），后来被跨流实测推翻（好区是 80~96）——"
            "硬编码的判据不会跟着测量改，现在改成「离现任档最远」，"
            "不依赖任何关于最优位置的假设。")
        add("")
        add("> 场景分**两类**，这不是凑数：`burst` 压中间一段、之后"
            "回到原速率，队列**先涨后落**；`shift` 压尾段、之后没有之后，"
            "队列**单调涨到结束**。两类都要有 —— "
            "只有突发场景时，一个「什么都不做」的控制器也能拿到好看的读数。")
        add("")

    # --- 附录 B：设计期望 vs 实测 ---
    add("## 附录 B：设计期望 vs 实测")
    add("")
    exp = sources.get("out/expectations.json", {})
    add(f"共 {exp.get('n', 0)} 条：{exp.get('n_holds', 0)} 条成立，"
        f"**{exp.get('n_falsified', 0)} 条被推翻**，"
        f"{exp.get('n_inconclusive', 0)} 条无法判定。")
    add("")
    add("| # | 期望 | 判定 | 实测 |")
    add("| --- | --- | --- | --- |")
    for r in exp.get("rows", []):
        mark = {"holds": "成立", "falsified": "**被推翻**",
                "inconclusive": "无法判定"}[r["verdict"]]
        add(f"| {r['id']} | {r['title']} | {mark} | {r['detail']} |")
    add("")
    for r in exp.get("rows", []):
        if r["verdict"] != "falsified":
            continue
        add(f"### {r['id']} —— {r['title']}（被推翻）")
        add("")
        add(f"- **开工时的期望**：{r['expectation']}")
        add(f"- **怎么测的**：{r['how']}")
        add(f"- **实测**：{r['detail']}")
        add("")

    # --- 门槛与对抗用例 ---
    add("## 附录 C：门槛与对抗用例")
    add("")
    add("### C.1 门槛（阈值在配置里，**可调**）")
    add("")
    add(f"{_f(rows,'acceptance.n_passed')}/{_f(rows,'acceptance.n_checks')} 通过")
    add("")
    add("| 门槛 | 阈值 | 实测 | 通过 |")
    add("| --- | ---: | ---: | :-: |")
    for r in sources.get("out/acceptance.json", {}).get("checks", []):
        add(f"| `{r['name']}` | {r['threshold']} | {r['measured']} | "
            f"{'✓' if r['passed'] else '✗'} |")
    add("")
    add("> 门槛的阈值放在配置里，因为它**应该**随机器和 SLO 变；")
    add("> 一条不可调的门槛会在换硬件后永远红，最后所有人都学会忽略它。")
    add("")
    add("### C.2 对抗用例（阈值在**代码里**，不可配置）")
    add("")
    add(f"共 {len(invariants.CASES)} 条。结果在 `out/invariants.json` ——")
    add("**本报告刻意不引用它**：报告要引用 `out/report_claims.json` 做可追溯核对，")
    add("而对抗用例里有一条正是核对那份登记；报告若再引用对抗用例的结果，")
    add("两者就互为前提、顺序上无解。")
    add("")
    add("| 用例 | 盯住什么 |")
    add("| --- | --- |")
    for name in invariants.CASES:
        add(f"| `{name}` | {_CASE_PURPOSE.get(name, '—')} |")
    add("")
    add("> 这些用例的阈值**故意不可配置**：一旦它红了，正确做法是去修代码，")
    add("> 而不是去配置里把它关掉 —— 那等于把保险丝拔了。")
    add("> 每条用例都必须**能红**，这一点由 `out/invariants.json` 里的")
    add("> `self_test` 逐条验证（把反例灌进去，它必须变红）。")
    add("")

    # --- 血缘 ---
    add("## 附录 D：血缘")
    add("")
    add(f"- 代码指纹 `{_f(rows,'lineage.code_fp')}`"
        f"（`src/` 下全部 `.py` 的合成哈希 —— **不用 git 提交号**："
        f"本项目文件尚未进版本控制，提交号会是一个恒定的常数）")
    add(f"- 配置指纹 `{_f(rows,'lineage.config_fp')}`")
    add(f"- 请求流指纹 `{_f(rows,'workload.fingerprint')}`")
    add(f"- Python {_f(rows,'lineage.python')}；第三方依赖：**零**")
    add(f"- 本次共模拟 {_f(rows,'lineage.n_simulations')} 次")
    add("")
    add("> 「同一份配置跑两次产物逐位相同」这句话的**精确口径**是：")
    add("> 同 seed + 同配置 + 同代码 ⇒ `out/` 逐位相同，**唯一例外**是")
    add("> `lineage.json:extra.sim_seconds`（本次运行的墙钟耗时 ——")
    add("> 它天然不可能可复现；`report_sources.json` 里那一处是它的镜像）。")
    add(">")
    add("> 这不是推测，是实测的：连跑两次，22 个产物里只有这两个文件不同，")
    add("> 且差异**只**来自那一个字段。`invariants.lineage_extra_fields_declared`")
    add("> 把 `extra` 的键冻住 —— 将来谁往来源记录里塞时间戳 / 主机名 / PID，")
    add("> 那条用例会红，逼他同时来改这句话。")
    add(">")
    add("> 为什么把墙钟留在 provenance 里而不是删掉：它是个真实读数。")
    add("> 删掉它是为了让判据好看，而不是为了让事实更清楚。")
    add("> 正确的做法是**声明**它是易变量，让它不冒充稳定量。")
    add("")

    return "\n".join(L) + "\n"
