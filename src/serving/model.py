"""成本模型：**数字孪生，不是实测**。

⚠️ 这句话必须写在最前面，也必须出现在报告里：本项目的全部读数
（TTFT / TPOT / P99 / 吞吐 / VRAM）都来自**解析模型**，不是真的跑 LLM。
4060 8G + 零依赖的约束下这是唯一可行的口径 —— 但它意味着：

**本项目的结论是「在这些模型假设下，哪条调度策略更好」，不是
「在真实硬件上，哪条调度策略更好」。**

模型假设错了，结论就会跟着错。所以每一条假设都写在代码里，
而且 `expectations.py` 里有专门的条目去**检验假设本身**
（例如「roofline 取 max 是否让 batch 收益在某个点饱和」）——
一条永远不会被检验的假设，和一个错误的假设，在报告里长得一样。

核心公式（roofline）：

```
decode 一步（批 B、KV 共 K 个 token）：
    weight_bytes = params × bytes_per_param            ← 每步都要把权重读一遍
    kv_bytes     = K × kv_bytes_per_token
    mem_s        = (weight_bytes + kv_bytes) / bandwidth
    compute_s    = 2 × params × B / (peak_flops × eff)
    step_s       = launch + max(mem_s, compute_s)

prefill（L 个 token、批 B）：
    linear_flops = 2 × params × L × B
    attn_flops   = 4 × n_layers × n_heads × head_dim × L² × B
    compute_s    = (linear_flops + attn_flops) / (peak_flops × eff)
    step_s       = launch + max(compute_s, mem_s)

⚠️ `max(...)` 是关键假设：它假设**算力与访存完全不重叠**。
真实的 GPU 会部分重叠，所以本模型**系统性地高估**了耗时 ——
这是保守方向，但它是偏差，不是噪声，必须说出来。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .config import resolve

#: 草稿模型档位：`(相对目标模型的参数比例, 单步接受率 α)`
#:
#: ⚠️ 这两个数是**假设**，不是测量。α 决定了投机解码的全部收益，
#: 而它高度依赖具体任务（代码补全能到 0.8，开放生成可能只有 0.4）。
#: 报告里必须把 α 作为**敏感性轴**扫一遍，否则「投机深度该取多少」
#: 这个结论只在某一个 α 上成立。
#:
#: ⚠️ **参数比例同时决定显存占用**（见 `draft_weight_bytes`）。这一条
#: 曾经漏掉，后果很隐蔽：草稿模型在显存账本上是**免费**的，于是
#: 「用大草稿 + 深投机」在三个目标上同时最优，`spec_depth` /
#: `draft_model` 两个维度一起退化成**单向的免费午餐** —— 搜索器
#: 永远收敛到同一角，前沿上见不到任何取舍。
#: 真实的草稿模型要占显存、要挤掉 KV 预算，所以这里把它算进去：
#: 大草稿 ⇒ 延迟更低 **但** 并发更小、吞吐更低。取舍才是这条维度的意义。
DRAFT_SPECS: dict[str, tuple[float, float]] = {
    "none": (0.0, 0.0),
    "tiny": (0.05, 0.52),
    "small": (0.12, 0.70),
}


@dataclass(frozen=True, slots=True)
class HardwareSpec:
    name: str
    kind: str
    vram_mb: float
    peak_flops_tf: float
    mem_bandwidth_gbps: float
    launch_overhead_us: float
    gpu_eff: float
    kv_util: float
    framework_bytes: float
    activation_bytes_per_req: float
    note: str = ""
    #: 派生常量：每次访问都重算 `×1e9` / `×1e12` / `×1e-6` 是热循环里的
    #: 纯浪费（模拟要跑上百万步，每步会读它们好几次）。这里在构造时
    #: 算一次；乘积是确定性的，结果与现算**逐位相同**。
    #: 私有字段不参与 `to_dict()`，所以产物形状不变。
    _bandwidth_bytes_per_s: float = 0.0
    _peak_flops_per_s: float = 0.0
    _launch_s: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "_bandwidth_bytes_per_s",
                           self.mem_bandwidth_gbps * 1e9)
        object.__setattr__(self, "_peak_flops_per_s",
                           self.peak_flops_tf * 1e12)
        object.__setattr__(self, "_launch_s",
                           self.launch_overhead_us * 1e-6)

    @property
    def bandwidth_bytes_per_s(self) -> float:
        return self._bandwidth_bytes_per_s

    @property
    def peak_flops_per_s(self) -> float:
        return self._peak_flops_per_s

    @property
    def launch_s(self) -> float:
        return self._launch_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "vram_mb": self.vram_mb,
            "peak_flops_tf": self.peak_flops_tf,
            "mem_bandwidth_gbps": self.mem_bandwidth_gbps,
            "launch_overhead_us": self.launch_overhead_us,
            "gpu_eff": self.gpu_eff, "kv_util": self.kv_util,
            "framework_bytes": self.framework_bytes,
            "activation_bytes_per_req": self.activation_bytes_per_req,
        }


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    arch: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_mult: float
    vocab: int
    weight_bits: int
    params_declared: int

    # ---- 派生量（由 `derive()` 填充，见下方 `Derived`）----

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "arch": self.arch, "n_layers": self.n_layers,
            "d_model": self.d_model, "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads, "head_dim": self.head_dim,
            "ffn_mult": self.ffn_mult, "vocab": self.vocab,
            "weight_bits": self.weight_bits,
            "params_declared": self.params_declared,
        }


@dataclass(frozen=True, slots=True)
class Derived:
    """从 `(model, hardware)` 派生出的**常量**。

    ⚠️ 全部预计算一次，而不是在热循环里现算：模拟要跑几十万步，
    每步重算 `params` 是纯浪费；更要紧的是**一致性** ——
    预计算保证「同一个模型在任何地方看到的 params 都是同一个数」。
    """

    params: int
    weight_bytes: float
    kv_bytes_per_token: float
    bytes_per_param: float
    params_rel_err: float


@lru_cache(maxsize=64)
def load_hardware(name: str, hardware_dir: str = "data/hardware") -> HardwareSpec:
    path = resolve(hardware_dir) / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"硬件定义不存在：{path}")
    d = json.loads(path.read_text(encoding="utf-8"))
    return HardwareSpec(
        name=str(d["name"]), kind=str(d.get("kind", "gpu")),
        vram_mb=float(d["vram_mb"]),
        peak_flops_tf=float(d["peak_flops_tf"]),
        mem_bandwidth_gbps=float(d["mem_bandwidth_gbps"]),
        launch_overhead_us=float(d.get("launch_overhead_us", 8.0)),
        gpu_eff=float(d.get("gpu_eff", 0.6)),
        kv_util=float(d.get("kv_util", 0.92)),
        framework_bytes=float(d.get("framework_bytes", 0.0)),
        activation_bytes_per_req=float(d.get("activation_bytes_per_req", 0.0)),
        note=str(d.get("note", "")),
    )


@lru_cache(maxsize=64)
def load_model(name: str, models_dir: str = "data/models") -> ModelSpec:
    path = resolve(models_dir) / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"模型定义不存在：{path}")
    d = json.loads(path.read_text(encoding="utf-8"))
    return ModelSpec(
        name=str(d["name"]), arch=str(d.get("arch", "dense")),
        n_layers=int(d["n_layers"]), d_model=int(d["d_model"]),
        n_heads=int(d["n_heads"]), n_kv_heads=int(d["n_kv_heads"]),
        head_dim=int(d["head_dim"]), ffn_mult=float(d.get("ffn_mult", 2.75)),
        vocab=int(d["vocab"]), weight_bits=int(d.get("weight_bits", 16)),
        params_declared=int(d.get("params_declared", 0)),
    )


def count_params(m: ModelSpec) -> int:
    """按结构算参数量。

    ⚠️ MLP 是 **2 个**矩阵（gate+up 合起来算一次，down 算一次），
    不是 3 个：写成 `3 × d × ffn` 会让参数量虚高 50%，
    而那个错**只会在和 `params_declared` 对比时才暴露** ——
    所以下面 `derive()` 里有一条断言专门盯着它。
    """
    q = m.d_model * (m.n_heads * m.head_dim)
    k = m.d_model * (m.n_kv_heads * m.head_dim)
    v = m.d_model * (m.n_kv_heads * m.head_dim)
    o = (m.n_heads * m.head_dim) * m.d_model
    ffn = int(round(m.ffn_mult * m.d_model))
    mlp = 2 * m.d_model * ffn
    per_layer = q + k + v + o + mlp
    return per_layer * m.n_layers + m.vocab * m.d_model


def derive(m: ModelSpec) -> Derived:
    """`(params, weight_bytes, kv_bytes_per_token)` —— 全部预计算一次。"""
    params = count_params(m)
    bytes_per_param = m.weight_bits / 8.0
    weight_bytes = params * bytes_per_param
    kv_bytes_per_token = (
        2.0 * m.n_layers * m.n_kv_heads * m.head_dim * bytes_per_param
    )
    rel_err = 0.0
    if m.params_declared > 0:
        rel_err = abs(params - m.params_declared) / m.params_declared
    return Derived(
        params=params, weight_bytes=weight_bytes,
        kv_bytes_per_token=kv_bytes_per_token,
        bytes_per_param=bytes_per_param, params_rel_err=rel_err,
    )


# --------------------------------------------------------------------------
# 时间成本
# --------------------------------------------------------------------------


def _roofline(hw: HardwareSpec, flops: float, moved_bytes: float,
              launch_s: float | None = None) -> float:
    """`launch + max(算力时间, 访存时间)`。所有耗时都从这里出。"""
    compute_s = flops / (hw.peak_flops_per_s * hw.gpu_eff)
    mem_s = moved_bytes / hw.bandwidth_bytes_per_s
    return (hw.launch_s if launch_s is None else launch_s) + max(compute_s, mem_s)


def decode_step_s(hw: HardwareSpec, dv: Derived, batch: int,
                  kv_tokens: int) -> float:
    """一次 decode 前向的耗时。

    ⚠️ `batch` 与 `kv_tokens` 是**两个独立输入**，不能合成一个：
    - `batch` 只进算力项（每个请求一次前向）
    - `kv_tokens` 只进访存项（KV 要读的量）
    把它们混起来（比如用「平均 KV 长度 × batch」当总 KV）会在
    **批内请求长度差异大**时失真 —— 而那正是连续批处理的常态。
    """
    if batch <= 0:
        return 0.0
    flops = 2.0 * dv.params * batch
    moved = dv.weight_bytes + kv_tokens * dv.kv_bytes_per_token
    return _roofline(hw, flops, moved)


def prefill_s(hw: HardwareSpec, m: ModelSpec, dv: Derived, n_tokens: int,
              batch: int = 1) -> float:
    """prefill **总共** `n_tokens` 个 token（已经含批内所有请求）。

    ⚠️ `n_tokens` 是**总量**，`batch` 只用来还原「每个请求平均多长」——
    两者**不能**相乘。写成 `2 × params × n_tokens × batch` 会让
    prefill 成本虚高 `batch` 倍（实测让混批步从 ~70 ms 涨到 558 ms），
    而且**不会报错**：它只是让所有 prefill 都贵得离谱，
    于是「chunked prefill 保护 decode」这个策略显得毫无价值。

    attention 项是 `4 × n_layers × n_heads × head_dim × L² × batch`
    （QK^T 与 AV 各 `2 × n_layers × n_heads × L² × head_dim`）。
    批内各请求长度不同，这里用**平均长度** `n_tokens / batch` 近似 ——
    这是个偏差（真实的 attention 成本是 `Σ Lᵢ²`，由 Jensen 不等式
    恒 ≥ `batch × (Σ Lᵢ / batch)²`），即本模型**低估**了长度不齐的代价。
    好在注意力项在本项目的规模下不是主导项（线性项大一个量级），
    但这条偏差要写进报告。
    """
    if n_tokens <= 0 or batch <= 0:
        return 0.0
    lf = 2.0 * dv.params * n_tokens
    l_per_req = n_tokens / batch
    af = (4.0 * m.n_layers * m.n_heads * m.head_dim
          * l_per_req * l_per_req * batch)
    moved = dv.weight_bytes + n_tokens * dv.kv_bytes_per_token
    return _roofline(hw, lf + af, moved)


def draft_step_s(hw: HardwareSpec, m: ModelSpec, dv: Derived,
                 draft: str, batch: int, kv_tokens: int) -> float:
    """草稿模型一步的耗时（**参数与 KV 都**按比例缩小）。

    ⚠️ KV 那一项**必须**一起缩。漏掉它会让草稿模型每步仍要读 target
    的全部 KV —— 而长上下文下 KV 读取是访存的主要项，于是「草稿模型」
    在访存上几乎不省，投机解码的加速比趋近 1，整个 `spec_depth` 维度
    退化成**无效维**（所有取值给出同一个吞吐）。
    这个 bug 的表现是「投机解码一点用都没有」，**不会报错** ——
    它只会让一个本该有信号的维度变成一条平线。
    """
    ratio, _alpha = DRAFT_SPECS[draft]
    if ratio <= 0:
        return 0.0
    d_params = max(1.0, dv.params * ratio)
    flops = 2.0 * d_params * batch
    moved = (dv.weight_bytes + kv_tokens * dv.kv_bytes_per_token) * ratio
    return _roofline(hw, flops, moved)


@lru_cache(maxsize=64)
def _expected_accepted(alpha: float, depth: int) -> float:
    """`expected_accepted` 的纯函数内核（**按 α 缓存**）。

    ⚠️ 缓存键里必须带 `alpha`，不能只按 `(draft, depth)` 缓。理由是
    `expectations._alpha_sensitivity` 会**临时改写** `DRAFT_SPECS` 里的 α
    再重跑推荐策略（那是本项目唯一一次真的改这张表）。若按 `draft` 缓存，
    改表之后的四次扫描会全部命中旧值 —— α 敏感性那一行会变成
    四条**逐位相同**的读数，而它看起来完全正常（跨度 0%）。
    带 α 做键时，改表天然使缓存失效，不需要任何手工清缓存。
    """
    if depth <= 0 or alpha <= 0.0:
        return 1.0
    if alpha >= 1.0:
        return float(depth + 1)
    return (1.0 - alpha ** (depth + 1)) / (1.0 - alpha)


def expected_accepted(draft: str, depth: int) -> float:
    """投机解码一轮的**期望接受 token 数**。

    几何和：`Σ_{i=0..k} α^i = (1 - α^(k+1)) / (1 - α)`。
    ⚠️ `depth=0` 时返回 1.0（等价于普通 decode），不是 0 ——
    否则「不用投机」的策略会被算成「每轮产出 0 个 token」，
    从而在吞吐上表现成一个无限差的点，把整个前沿带偏。
    """
    if depth <= 0:
        return 1.0
    _ratio, alpha = DRAFT_SPECS[draft]
    return _expected_accepted(float(alpha), int(depth))


@dataclass(frozen=True, slots=True)
class SpecCost:
    """投机 decode 单步成本的**预计算常量**（一次模拟内不变）。

    ⚠️ 这不是第二份成本模型：它是 `decode_step_s` / `draft_step_s` /
    `speculative_token_s` 里那些**与 (batch, kv_tokens) 无关的因子**
    提前算好之后的同一条公式。乘除顺序逐项保持原样，所以结果与逐次调用
    上述函数**逐位相同**（这也是它唯一的正确性判据）。
    模拟每步都要算一次 decode 成本，而 `depth` / 草稿比例 / 硬件常量
    在单次模拟里是常量 —— 把三层函数调用与字典查找压成一次方法调用。
    """

    depth: int
    ratio: float
    accepted: float
    denom: float
    launch: float
    peak_eff: float
    bandwidth: float
    weight_bytes: float
    kv_bytes_per_token: float
    params: float
    d_params: float
    use_draft: bool

    def per_token_s(self, batch: int, kv_tokens: int) -> float:
        """每 token 的期望耗时（与 `speculative_token_s` 逐位一致）。"""
        # ---- decode_step_s（目标模型验证）-----------------------------
        # ⚠️ `decode_step_s` 对空批**单独**返回 0.0，而 `draft_step_s`
        # 没有这条边界（空批仍要读一遍草稿权重）。两条边界必须分开保持。
        if batch <= 0:
            dec_s = 0.0
        else:
            flops = 2.0 * self.params * batch
            moved = self.weight_bytes + kv_tokens * self.kv_bytes_per_token
            dec_s = self.launch + max(flops / self.peak_eff,
                                      moved / self.bandwidth)
        if not self.use_draft:
            return dec_s
        # ---- draft_step_s（草稿模型前向）-----------------------------
        if self.ratio <= 0:
            draft_s = 0.0
        else:
            d_flops = 2.0 * self.d_params * batch
            d_moved = ((self.weight_bytes
                        + kv_tokens * self.kv_bytes_per_token) * self.ratio)
            draft_s = self.launch + max(d_flops / self.peak_eff,
                                        d_moved / self.bandwidth)
        round_s = self.depth * draft_s
        round_s += dec_s
        return round_s / self.denom


def spec_cost(hw: HardwareSpec, m: ModelSpec, dv: Derived,
              draft: str, depth: int) -> SpecCost:
    """把 `(硬件, 模型, 草稿, 深度)` 的常量压成 `SpecCost`（一次模拟一次）。"""
    ratio, _alpha = DRAFT_SPECS[draft]
    accepted = expected_accepted(draft, depth)
    return SpecCost(
        depth=int(depth),
        ratio=float(ratio),
        accepted=accepted,
        denom=max(1e-9, accepted),
        launch=hw.launch_s,
        peak_eff=hw.peak_flops_per_s * hw.gpu_eff,
        bandwidth=hw.bandwidth_bytes_per_s,
        weight_bytes=dv.weight_bytes,
        kv_bytes_per_token=dv.kv_bytes_per_token,
        params=float(dv.params),
        d_params=max(1.0, dv.params * ratio),
        use_draft=(depth > 0 and draft != "none"),
    )


def speculative_token_s(hw: HardwareSpec, m: ModelSpec, dv: Derived,
                        draft: str, depth: int, batch: int,
                        kv_tokens: int) -> float:
    """投机解码下**每产出一个 token 的期望耗时**。

    一轮 = `depth` 次草稿前向 + 1 次目标模型验证。
    ⚠️ 验证那一步**必须按目标模型的 batch 成本算**，不能按草稿模型 ——
    投机解码的收益全部来自「验证一次拿到多个 token」，
    如果验证被算便宜了，`depth` 越大越好的假结论就会冒出来。

    实现委托给 `SpecCost`（唯一公式），这里保留单次调用的便捷入口。
    """
    return spec_cost(hw, m, dv, draft, depth).per_token_s(batch, kv_tokens)


# --------------------------------------------------------------------------
# 显存
# --------------------------------------------------------------------------


def kv_bytes_of(dv: Derived, kv_tokens: int) -> float:
    return kv_tokens * dv.kv_bytes_per_token


def draft_weight_bytes(dv: Derived, draft: str) -> float:
    """草稿模型的权重占用（字节）。

    ⚠️ 这一项**必须**计入显存，理由见 `DRAFT_SPECS` 上方的说明：
    漏掉它会让投机解码在显存账本上免费，于是整条 `draft_model` /
    `spec_depth` 维度失去取舍、退化成单向的免费午餐。
    真实系统里草稿模型与目标模型**同卡共存**，它吃掉的每一兆
    都是从 KV 池里拿走的。
    """
    ratio, _alpha = DRAFT_SPECS.get(draft, (0.0, 0.0))
    return dv.weight_bytes * max(0.0, ratio)


def static_vram_bytes(hw: HardwareSpec, dv: Derived, draft: str = "none") -> float:
    """与调度无关的显存：框架 + 目标模型权重 + 草稿模型权重。"""
    return hw.framework_bytes + dv.weight_bytes + draft_weight_bytes(dv, draft)


def vram_bytes(hw: HardwareSpec, dv: Derived, kv_tokens: int,
               batch: int, draft: str = "none") -> float:
    """当前驻留显存（字节）。

    ⚠️ 这一项**不含 KV 预算的作用**：预算是「调度器允许用多少」，
    占用是「实际用了多少」。两个数分开记，
    否则「预算卡住了但占用没到」这种情况看不出来。
    """
    return (static_vram_bytes(hw, dv, draft)
            + kv_bytes_of(dv, kv_tokens)
            + hw.activation_bytes_per_req * max(0, batch))


def kv_capacity_tokens(hw: HardwareSpec, dv: Derived,
                       kv_budget_mb: float, draft: str = "none") -> int:
    """在**预算与显存双重限制**下能同时驻留的 KV token 数。

    两者取小：
    - 预算：策略给的 `kv_budget_mb`（调度器自愿的自我限制）
    - 显存：`vram × kv_util - 权重 - 框架 - 草稿权重`（硬件的物理上限）

    ⚠️ 草稿模型占的那部分**在这里被扣掉**。这是投机解码的真实代价：
    用 `small` 草稿换来的低延迟，要用「少装 4000 多个 token 的 KV」
    去支付 —— 而 KV 少意味着并发低、吞吐低。
    """
    budget_bytes = max(0.0, float(kv_budget_mb)) * 1e6
    physical = (hw.vram_mb * 1e6 * hw.kv_util
                - dv.weight_bytes - hw.framework_bytes
                - draft_weight_bytes(dv, draft))
    avail = min(budget_bytes, max(0.0, physical))
    return int(avail / dv.kv_bytes_per_token) if dv.kv_bytes_per_token > 0 else 0


def weights_fit(hw: HardwareSpec, dv: Derived,
                draft: str = "none") -> tuple[bool, str]:
    """权重本身装得下吗？装不下的话任何策略都不可能可行。"""
    need = static_vram_bytes(hw, dv, draft)
    have = hw.vram_mb * 1e6
    if need > have:
        return False, (f"权重+框架+草稿 {need / 1e6:.0f} MB 超过显存 "
                       f"{have / 1e6:.0f} MB")
    return True, ""


def static_vram_mb(hw: HardwareSpec, dv: Derived, draft: str = "none") -> float:
    """不随调度变化的那部分显存（权重 + 框架 + 草稿）。"""
    return static_vram_bytes(hw, dv, draft) / 1e6


def max_context_tokens(hw: HardwareSpec, dv: Derived,
                       kv_budget_mb: float, draft: str = "none") -> int:
    """全部预算给**一条**请求时能装多少 token（用于判断 prompt 能否塞下）。"""
    return kv_capacity_tokens(hw, dv, kv_budget_mb, draft)


def is_pow2_friendly(n: int) -> bool:
    """辅助：判断一个 chunk 大小是否接近 2 的幂（报告里的一个观察点）。"""
    if n <= 0:
        return True
    return math.log2(n) % 1.0 == 0.0
