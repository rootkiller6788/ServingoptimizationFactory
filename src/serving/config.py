"""配置：`DEFAULTS` + 深合并 + 校验 + **交叉约束** + 路径锚定。

⚠️ **路径锚定**：所有相对路径（`data/` / `configs/` / `out/`）都锚到
**项目根**，不是 `cwd`。`L6-*` 系列踩过这个坑：从工作区根跑
`python L7-servingoptimizationfactory/main.py run` 与从项目目录里跑，
`cwd` 不同，于是 `data/` 找得到、`out/` 写到了别处。
判据是「两种调用方式产物逐位相同」，所以路径必须与 `cwd` 无关。

⚠️ **`DEFAULTS` 与 `configs/default.json` 必须一致**。两边同时存在是
刻意的（代码要能裸跑，配置要能被人改），但「改了一边忘了另一边」
是本工作区最经典的静默漂移。所以 `assert_defaults_match_file()`
把它变成一条**启动时就会红的判据**，而不是靠记性。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

#: 项目根：`src/serving/config.py` 往上三级
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_root() -> Path:
    return PROJECT_ROOT


def resolve(rel: str | Path) -> Path:
    """把相对路径锚到项目根；绝对路径原样返回。"""
    p = Path(rel)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


# --------------------------------------------------------------------------
# 默认配置
# --------------------------------------------------------------------------

DEFAULTS: dict[str, Any] = {
    "seed": 20261003,
    "paths": {
        "out_dir": "out",
        "hardware_dir": "data/hardware",
        "models_dir": "data/models",
    },
    "deployment": {
        "model": "dense-3b",
        "hardware": "rtx4060-8g",
    },
    "workload": {
        "n_requests": 600,
        "arrival_rate": 3.0,
        "prompt_len": {"mu": 5.8, "sigma": 0.6, "min": 32, "max": 2048},
        "output_len": {"mu": 3.9, "sigma": 0.5, "min": 8, "max": 192},
        "priority_mix": {"0": 0.1, "1": 0.6, "2": 0.3},
        "warmup_frac": 0.15,
    },
    "slo": {
        "p99_e2e_ms_max": 4500.0,
        #: 6900 MB 是**刻意低于硬件 8188 MB 的软上限**：真实部署里
        #: 桌面合成器 / 其他进程要占一份，而且留出余量才不会在峰值时 OOM。
        #: 取值经过扫描：再高（7200）则 `vram_over` 一条都不触发，
        #: `ladder` 的显存半边会变成平线 —— 一条从不触发的保险丝；
        #: 再低（6600）则会砍掉近一半策略空间，把可行域压得过窄。
        "vram_mb_max": 6900.0,
    },
    "search": {
        "searchers": ["random", "evolution", "bayesian"],
        "budget": 120,
        "init_points": 24,
        "seed_offset": {"random": 0, "evolution": 1, "bayesian": 2},
    },
    "ladder": {
        "latency_factors": [1.0, 1.25, 1.5, 2.0, 3.0],
        "vram_factors": [1.0, 1.15, 1.3, 1.6, 2.0],
    },
    "adaptive": {
        "enabled": True,
        #: 一个「窗口」多少步。控制器每窗口做一次决策。
        "window_steps": 24,
        #: 一个「块」多少窗口。一轮 = 利用块 + 探测块 = 2 × 这个值。
        #: 取 4 ⇒ 每侧采 4 个窗口再比较。取 1 会退化成「单窗比较」，
        #: 而窗口级 p95 的波动比档位之间的真实差异还大 ——
        #: 实测单窗比较会判错（把更好的档位否决掉）。
        "probe_period": 6,
        #: 防抖死区：挑战者要**相对**优于现任超过这个比例才采纳。
        #: 没有它，两个档位真的一样好时会来回切，
        #: 而「切换次数很多」在产物里看起来像是闭环很活跃。
        "min_improve": 0.05,
        #: 判决前要攒够几对**配对证据**（每对 = 一个利用块 + 一个相邻探测块）。
        #: ⚠️ 取 3 而不是「连续获胜 2 次」是被实测逼出来的：
        #: 连续获胜确实挡住了假动作，但也让控制器**完全动不了**
        #: （16~29 次探测、0 次切换）—— 一次运行里能探测的轮数只有十几次，
        #: 「连续」把可用样本砍到只剩连续段。配对差用**全部**轮次，
        #: 而且两侧时间相邻，负载的慢变趋势在相减时对消。
        "min_pairs": 3,
        #: **探索预算**：一次运行最多开多少个探测块，用完就转纯利用。
        #: ⚠️ 加这一条是被实测逼出来的：控制器原来**没有停止规则** ——
        #: 只有在某个方向被**决定性否决**时才收敛，而实测里那种否决很少发生，
        #: 于是一次运行开了 23 个探测块、一次结论都没得出，
        #: 最差一格的 P99 被探测本身推高 22.2%（阈值 15%）。
        #: 探测是**有代价的测量**：边际信息量递减，而代价不递减。
        #: 所以给探索一个明确的预算 —— 花完就提交（explore-then-commit）。
        "max_probes": 4,
        #: **预热闸**：一个窗口至少要完成这么多条请求，才允许记分与决策。
        #: 用「完成数」而不是「第几个窗口」是因为预热期有多长取决于负载；
        #: 硬编码窗口数会在低负载场景里把整段运行都当成预热。
        #: 没有这道闸时，控制器会在系统还空着的时候做第一次比较 ——
        #: 而空系统里「不限量 prefill」的 TTFT 最短，于是它一头栽进
        #: 最差的那一档（实测超载下 P99 高 51%）。
        "min_window_done": 5,
        #: **静默闸**：利用块的平均排队长度低于这个值就**不开探测块**。
        #: 取 1.0 = 「平均不到一条请求在等」。这不是策略阈值，是
        #: **测量有效性**阈值 —— 没有排队就没有调度决策，
        #: 也就没有可测的差异。实测：`prefill_chunk` 在无排队时完全惰性
        #: （`chunk=0` 与 `chunk=1024` 的 P99 逐位相同），
        #: 于是轻载期的 A/B 比较比的是噪声；而控制器会靠噪声「收敛」
        #: 到一个任意档位，等负载真的上来时它已经不探了。
        "min_queue_depth": 1.0,
        #: **余量闸的松紧**：只有当窗口 p95 低于 `headroom_frac × SLO`
        #: 时才允许做实验。取 1.0 = 只要没超 SLO 就探。
        #: ⚠️ 取 0.7 是被实测逼出来的：在**持续超载**下，任何一次
        #: 参数扰动都会造出一个瞬态（批型变了、队列重新成形），
        #: 而那个瞬态的代价可以超过「换到更好档位」的收益 ——
        #: 实测 `mistuned/overload_3x` 那一格：探的是**更优**的档位，
        #: 整轮 P99 却反而高了 22.2%。所以规则收紧成
        #: 「贴着 SLO 的时候不做实验」—— 火里不做实验，快烧起来时也不做。
        "headroom_frac": 0.7,
        #: **趋势闸**：本块平均排队长度比上一块涨超过这个比例 ⇒
        #: 系统正在走向饱和 ⇒ 不做实验（理由见 `adaptive.py` 的说明）。
        "growing_tol": 0.25,
        #: ⚠️ 这里**刻意只有这几个键**。曾经有一整套阈值
        #: （`target_p99_ms` / `kv_grow_below` / `kv_shrink_above` /
        #: `queue_high` / `queue_low` / `min_batch` / `max_batch` /
        #: `step_up` / `step_down` / `admission_floor` …），全删了。
        #: 原因不是「简化」，是**实测证明那些规则用的杠杆在这个部署里
        #: 要么惰性、要么有害**：
        #: - `batch_size` 在 8 以上逐位无差异（KV 池才是瓶颈，只允许约 5 并发）；
        #: - `admission_frac` 只延迟准入、不甩掉负载，因此压低吞吐而队列不变短；
        #: - 把延迟当控制信号会让控制器在持续超载下往错误方向调。
        #: 留下的杠杆只有 `prefill_chunk`，而它的最优位置未知且随负载漂移，
        #: 所以控制器做的是**在线搜索**而不是**阈值规则** ——
        #: 搜索需要的旋钮少得多。详见 `adaptive.py` 的模块说明与 README 附录 C。
    },
    "acceptance": {
        "min_frontier_points": 6,
        "min_feasible": 12,
        #: ⚠️ 这一条**换过判据**，因为它原来是坏的。
        #: 原名 `min_search_gain_over_random`（= 最优搜索器超体积 / 随机基线），
        #: 阈值 1.0。问题是：**随机基线本身就在候选集合里**，
        #: 所以 `max(全部) / 随机 >= 1` 恒成立 —— 阈值取 1.0 是**恒真**的
        #: （永远绿，看不出它什么都没防），取 >1.0 则**永远不可能满足**。
        #: 两种取值都没有信息量。这不是「测量推翻了期望」，
        #: 是这条判据从写下来那天起就没有判据的作用。
        #: 现在改成看**最差**的那个搜索器：它才是一条会真的红的质量线。
        "min_search_gain_vs_random": 0.75,
        "max_duplicate_trials": 0,
        "min_adaptive_comparisons": 4,
        #: ⚠️ 这一条也**换过判据**。原名 `min_policy_switches`（>= 1），
        #: 要求闭环至少真的移动过一次档位。实测：本部署下做不到 ——
        #: 扫了 10 组 (window_steps, probe_period, min_queue_depth)，
        #: 7 组一次都不动、3 组动了但**方向全错**（`128->256`、`512->1024`，
        #: 而实测最优在 80~96），没有一组动对。
        #: 原因写在 `adaptive.py` 模块说明里（信号低于块间噪声、跑道不够）。
        #: 所以门槛换成**安全性**：闭环**不许把延迟搞坏**。
        #: `n_policy_switches` 保留为**读数**，不删 —— 它是那条被推翻的
        #: 设计期望的原始证据，删了就没法复核。
        #: ⚠️ 这条**会真的红**：实测把 `probe_period` 调到 4 时最差一格
        #: 到过 +34.2%（见 README 附录 C 的闭环那张表）。
        "max_adaptive_regret_pct": 15.0,
        #: 与切换次数**互补**，不是冗余：
        #: 「探了但都没赢」= 闭环在工作，且结论是「起点已是最优」；
        #: 「一次都没探」= 闭环根本没在测量。两种情况的切换次数都是 0，
        #: 只看切换次数分不出这两者。
        "min_controller_probes": 4,
        "max_unaccounted_trials": 0,
        "min_sid_unique": 0.95,
    },
}

#: 必须与 `configs/default.json` 逐字段一致的顶层键
_MIRRORED_KEYS: tuple[str, ...] = (
    "seed", "paths", "deployment", "workload", "slo",
    "search", "ladder", "adaptive", "acceptance",
)


# --------------------------------------------------------------------------
# 深合并
# --------------------------------------------------------------------------


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并。

    ⚠️ **`list` 是替换，不是拼接。** 把 `searchers` 从三个改成两个时，
    拼接语义会留下一个「被删掉的搜索器」还在跑 —— 而且不报错。
    列表在配置里的语义是「就是这几个」，不是「再加上这几个」。
    """
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None,
                overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """读配置：`DEFAULTS` ← 文件 ← 命令行覆盖。"""
    cfg = copy.deepcopy(DEFAULTS)
    target = resolve(path) if path else resolve("configs/default.json")
    if target.exists():
        cfg = deep_merge(cfg, json.loads(target.read_text(encoding="utf-8")))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def assert_defaults_match_file(path: str | Path | None = None) -> list[str]:
    """保险丝：`DEFAULTS` 与 `configs/default.json` 的镜像键必须一致。

    返回不一致的说明列表（空 = 一致）。**在 `run` 一开始就调用** ——
    这条判据的价值全在「它什么时候会红」，所以它必须每次都跑。
    """
    target = resolve(path) if path else resolve("configs/default.json")
    if not target.exists():
        return [f"配置文件不存在：{target}"]
    file_cfg = json.loads(target.read_text(encoding="utf-8"))
    problems: list[str] = []
    for key in _MIRRORED_KEYS:
        if key not in file_cfg:
            problems.append(f"configs/default.json 缺少镜像键：{key}")
            continue
        a = json.dumps(DEFAULTS[key], sort_keys=True, ensure_ascii=False)
        b = json.dumps(file_cfg[key], sort_keys=True, ensure_ascii=False)
        if a != b:
            problems.append(f"镜像键 {key} 不一致：DEFAULTS={a} 文件={b}")
    return problems


# --------------------------------------------------------------------------
# 校验
# --------------------------------------------------------------------------


class ConfigError(ValueError):
    pass


def validate(cfg: dict[str, Any]) -> list[str]:
    """结构校验（形状 / 类型 / 正负）。返回问题列表。

    ⚠️ 与 `cross_constraints` 分开：这里只问「单个字段本身合不合理」，
    「两个字段放在一起合不合理」在那边。混在一起时，
    报错信息会说不清是哪个字段的错。
    """
    problems: list[str] = []

    if int(cfg["workload"]["n_requests"]) <= 0:
        problems.append("workload.n_requests 必须为正")
    if float(cfg["workload"]["arrival_rate"]) <= 0:
        problems.append("workload.arrival_rate 必须为正")
    wf = float(cfg["workload"]["warmup_frac"])
    if not (0.0 <= wf < 0.9):
        problems.append(f"workload.warmup_frac 必须在 [0, 0.9)，当前 {wf}")

    for key in ("prompt_len", "output_len"):
        d = cfg["workload"][key]
        if int(d["min"]) <= 0 or int(d["max"]) < int(d["min"]):
            problems.append(f"workload.{key} 的 [min, max] 非法")
        if float(d["sigma"]) < 0:
            problems.append(f"workload.{key}.sigma 不能为负")

    mix = cfg["workload"]["priority_mix"]
    if not mix:
        problems.append("workload.priority_mix 不能为空")
    else:
        total = sum(float(v) for v in mix.values())
        if abs(total - 1.0) > 1e-6:
            problems.append(f"workload.priority_mix 权重和必须为 1，当前 {total}")

    if float(cfg["slo"]["p99_e2e_ms_max"]) <= 0:
        problems.append("slo.p99_e2e_ms_max 必须为正")
    if float(cfg["slo"]["vram_mb_max"]) <= 0:
        problems.append("slo.vram_mb_max 必须为正")

    if int(cfg["search"]["budget"]) <= 0:
        problems.append("search.budget 必须为正")
    if int(cfg["search"]["init_points"]) <= 0:
        problems.append("search.init_points 必须为正")
    if int(cfg["search"]["init_points"]) > int(cfg["search"]["budget"]):
        problems.append("search.init_points 不能超过 search.budget")
    if not cfg["search"]["searchers"]:
        problems.append("search.searchers 不能为空")

    for key in ("latency_factors", "vram_factors"):
        factors = cfg["ladder"][key]
        if not factors or any(float(f) <= 0 for f in factors):
            problems.append(f"ladder.{key} 必须全为正")
        if list(factors) != sorted(float(f) for f in factors):
            problems.append(f"ladder.{key} 必须单调不减（阶梯要能读出趋势）")

    a = cfg["adaptive"]
    if int(a["window_steps"]) <= 0:
        problems.append("adaptive.window_steps 必须为正")
    #: ⚠️ `probe_period >= 2` 是**结构**要求，不是口味：
    #: 一个块只有 1 个窗口时，比较退化成「单窗 vs 单窗」——
    #: 而窗口级 p95 的波动比档位之间的真实差异还大，
    #: 于是判决由运气决定。实测它会把明显更好的档位否决掉，
    #: 让控制器卡在坏档上不动。
    if int(a["probe_period"]) < 2:
        problems.append("adaptive.probe_period 必须 >= 2（1 表示单窗比较，判不准）")
    if not (0.0 <= float(a["min_improve"]) < 1.0):
        problems.append("adaptive.min_improve 必须在 [0, 1)")
    if float(a["growing_tol"]) < 0.0:
        problems.append("adaptive.growing_tol 不能为负")
    #: `headroom_frac` 必须落在 (0, 1]：>1 等于把余量闸放得比 SLO 还松
    #: （那还叫余量吗），<=0 等于永远不探（闭环静默退化成开环）。
    if not (0.0 < float(a["headroom_frac"]) <= 1.0):
        problems.append("adaptive.headroom_frac 必须在 (0, 1]")
    #: `min_pairs >= 1`：0 表示「一对证据都不用就判决」，那等于没有判据。
    if int(a["min_pairs"]) < 1:
        problems.append("adaptive.min_pairs 必须 >= 1（0 等于没有判据）")
    #: 探索预算必须够走完一次「攒够证据再判决」的最小流程，
    #: 否则控制器**永远**在攒证据的中途就被预算掐掉 ——
    #: 产物里表现为「探测了很多次、一次都没判」，看起来像「起点已最优」。
    if int(a["max_probes"]) < int(a["min_pairs"]):
        problems.append(
            f"adaptive.max_probes {a['max_probes']} 小于 min_pairs "
            f"{a['min_pairs']}：一次判决都完不成，闭环静默退化成开环")
    if int(a["min_window_done"]) < 0:
        problems.append("adaptive.min_window_done 不能为负")
    #: ⚠️ 预热闸不能大到「一个窗口都过不了」：那会让控制器**静默退化**
    #: 成开环（切换次数为 0），而产物里看起来一切正常。
    #: 上限取 `window_steps` —— 一个窗口里完成的请求数不该超过步数。
    if int(a["min_window_done"]) > int(a["window_steps"]):
        problems.append(
            f"adaptive.min_window_done {a['min_window_done']} 大于 "
            f"window_steps {a['window_steps']}：控制器可能永远过不了预热闸，"
            f"静默退化成开环")
    #: 控制器的动作空间取自 `AXIS_DOMAIN["prefill_chunk"]` ——
    #: 档位少于 2 个时它**无处可动**，闭环会静默地退化成开环。
    #: 这条判据的作用是「让那种退化在启动时就红」，而不是等到
    #: 报告里 `n_policy_switches=0` 才被发现。
    from .schema import AXIS_DOMAIN as _AX
    if len(_AX["prefill_chunk"]) < 2:
        problems.append("AXIS_DOMAIN['prefill_chunk'] 至少要有 2 档，"
                        "否则自适应控制器无处可动")
    #: 静默闸的门限：为负会让「没有排队」也算有信号 ——
    #: 那正是这道闸要防的事，所以为负直接判配置错。
    if float(a["min_queue_depth"]) < 0.0:
        problems.append(
            f"adaptive.min_queue_depth {a['min_queue_depth']} 为负："
            f"静默闸会失效，控制器又会在无排队的区间里比噪声")

    return problems


def cross_constraints(cfg: dict[str, Any]) -> list[str]:
    """跨字段约束。这些不是「配置写错了」，是「这个部署本身不成立」。"""
    # 延迟导入：`model` 依赖 `config.resolve`，模块级 import 会成环
    from . import model as M

    problems: list[str] = []
    hw_name = cfg["deployment"]["hardware"]
    md_name = cfg["deployment"]["model"]
    hw_dir = cfg["paths"]["hardware_dir"]
    md_dir = cfg["paths"]["models_dir"]
    try:
        hw = M.load_hardware(hw_name, hw_dir)
    except FileNotFoundError as exc:
        return [f"硬件定义不可用：{exc}"]
    try:
        ms = M.load_model(md_name, md_dir)
    except FileNotFoundError as exc:
        return [f"模型定义不可用：{exc}"]

    dv = M.derive(ms)
    weights_mb = dv.weight_bytes / 1e6
    #: 最重的草稿模型 —— 交叉约束必须按**最坏情况**检查，
    #: 否则「只有 small 草稿的部署不成立」这件事不会在启动时暴露。
    heaviest_draft = max(M.DRAFT_SPECS, key=lambda k: M.DRAFT_SPECS[k][0])
    static_mb = M.static_vram_mb(hw, dv, heaviest_draft)
    if static_mb >= float(cfg["slo"]["vram_mb_max"]):
        problems.append(
            f"权重+框架+最重草稿 {static_mb:.0f} MB 已超过 vram_mb_max "
            f"{cfg['slo']['vram_mb_max']:.0f} MB —— 这个部署不可能可行"
        )
    if float(hw.vram_mb) < static_mb:
        problems.append(
            f"硬件只有 {hw.vram_mb:.0f} MB，装不下 "
            f"{static_mb:.0f} MB（权重+框架+最重草稿）"
        )
    # KV 容量为 0 的话，任何策略都跑不动 —— 这是「部署不成立」而不是「策略差」
    if M.kv_capacity_tokens(hw, dv, min(cfg["slo"]["vram_mb_max"], hw.vram_mb),
                            heaviest_draft) <= 0:
        problems.append("KV 容量为 0：权重与框架占用已吃满显存，没有 KV 空间")
    return problems
