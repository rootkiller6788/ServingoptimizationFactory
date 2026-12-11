"""策略空间：定义、**结构剪枝**、枚举、采样、变异。

⚠️ **两种约束，分得很开：**

| | 在哪 | 什么时候判 | 不满足时 |
| --- | --- | --- | --- |
| **结构约束** | 本模块 | 生成策略时 | 这个组合**根本不生成** |
| **性能约束** | `constraints.py` | 评估完之后 | 记为不可行，**但保留读数** |

结构约束是「这个组合自相矛盾」（比如不用投机却配了草稿模型），
性能约束是「这个组合合法但达不到 SLO」。混在一起会让
「被挡掉多少」这个读数失去意义 —— 分不清是空间设计的问题还是硬件的问题。

⚠️ **空间大小本身是一个产出。** 全空间 46 万、剪枝后约 17 万、
搜索预算 120 —— 这三个数的比例就是「为什么必须搜索」的**量化论证**，
比任何形容词都硬。它们会被算出来并写进报告（不硬编码）。
"""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Any, Iterator

from .rng import Rng
from .schema import AXIS_DOMAIN, AXIS_ORDER, Strategy

#: 结构剪枝规则的名字（报告里逐条列出「哪条规则剪掉了多少」）
STRUCTURE_RULES: tuple[str, ...] = (
    "static_no_chunk",
    "spec_draft_consistent",
    "decode_within_batch",
)


def structure_violations(s: Strategy) -> tuple[str, ...]:
    """返回被违反的结构规则（空 = 合法）。

    三条规则各自的理由：

    1. **`static_no_chunk`**：静态批模式下 `prefill_chunk` 必须为 0。
       分块 prefill 的全部意义是「让长 prefill 不阻塞正在 decode 的请求」，
       而这**需要连续批处理的混批机制**。静态批下把一次 prefill 拆成多块，
       只是把一次 launch 变成多次 launch —— 纯亏，没有任何补偿。
       这不是「参数不合法」，是「这个组合的语义不成立」。

    2. **`spec_draft_consistent`**：`spec_depth` 与 `draft_model` 必须
       同开同关。配了草稿模型却不用（depth=0）会让显存账目里多出
       一份不存在的权重；开了投机却没有草稿模型则是无意义的配置。
       ⚠️ 这条是**双向**的 —— 只查一个方向会在另一边漏出一个
       「depth>0 且 draft=none」的洞，而那个洞会让 `expected_accepted`
       读到 `α=0` 并静默退化成普通 decode（看起来能跑，其实策略没生效）。

    3. **`decode_within_batch`**：`decode_batch <= batch_size`。
       解码批是单步批的一部分，不可能比总批还大。
    """
    out: list[str] = []
    if not s.continuous and s.prefill_chunk != 0:
        out.append("static_no_chunk")
    if (s.spec_depth > 0) != (s.draft_model != "none"):
        out.append("spec_draft_consistent")
    if s.decode_batch > s.batch_size:
        out.append("decode_within_batch")
    return tuple(out)


def is_valid(s: Strategy) -> bool:
    return not structure_violations(s)


#: `iter_all` 用位置参数构造 `Strategy`，所以字段顺序**必须**与
#: `AXIS_ORDER` 一致。这条契约由 `schema` 的模块文档声明；这里在
#: import 时把它变成一条会立刻炸的判据 —— 位置构造一旦错位，
#: 会把 `batch_size` 装成 `continuous` 之类的值，且**不会报错**。
if tuple(Strategy.__dataclass_fields__) != AXIS_ORDER:  # pragma: no cover
    raise RuntimeError("Strategy 字段顺序与 AXIS_ORDER 不一致："
                       f"{tuple(Strategy.__dataclass_fields__)} != {AXIS_ORDER}")


def iter_all() -> Iterator[Strategy]:
    """**未剪枝**的笛卡尔积（顺序确定：按 `AXIS_ORDER` 与列表顺序）。

    ⚠️ 用位置参数构造（`Strategy(*combo)`）而不是 `Strategy(**dict(...))`：
    后者每个组合都要建字典、查关键字再解包。全空间 64.5 万组合下，
    那一步就是可观的开销，而字段顺序已由上面的 import 时判据锁死。
    """
    for combo in itertools.product(*(AXIS_DOMAIN[k] for k in AXIS_ORDER)):
        yield Strategy(*combo)


def iter_valid() -> Iterator[Strategy]:
    """剪枝后的空间。**顺序与 `iter_all` 一致**（只是过滤）。"""
    for s in iter_all():
        if not structure_violations(s):
            yield s


#: 结构剪枝规则实际读取的维度。`space_stats` 只在这些维度上做笛卡尔积，
#: 其余维度（优先级 / 等待上限 / KV 预算 / 准入）与规则无关，按**独立
#: 维度**乘算即可。
#:
#: ⚠️ 这个集合与规则实现是**联动**的：若某条规则改成读取新维度，
#: 这里必须同步，否则统计会漏算。兜底判据是
#: `invariants.strategy_space_stats_are_computed` —— 它仍然做**全空间**
#: 实际枚举，并把结果与这里逐数对比；漏算会让那条用例变红。
_RULE_AXES: tuple[str, ...] = (
    "batch_size", "continuous", "prefill_chunk", "decode_batch",
    "spec_depth", "draft_model",
)


def space_stats() -> dict[str, Any]:
    """空间规模统计 —— 报告里「为什么必须搜索」的量化依据。

    ⚠️ **算出来，不写死。** 加一个维度取值就会变，硬编码的数字
    改一次配置就变成谎话（这是本工作区最忌讳的东西）。

    ⚠️ 这里**不做全空间枚举**：全空间有 64.5 万个组合，而为每个组合
    构造一个 `Strategy` 只为了跑三条结构规则是纯开销。三条规则只读
    6 个维度（见 `_RULE_AXES`），所以枚举这 6 维（3360 组），
    再把与规则无关的 4 维按乘积放大。结果与全枚举逐数相同，
    由上面的对抗用例持续核对（它不依赖本函数的实现，走独立的全枚举）。
    """
    axis_sizes = {k: len(AXIS_DOMAIN[k]) for k in AXIS_ORDER}
    raw = 1
    for n in axis_sizes.values():
        raw *= n

    other = 1
    for k in AXIS_ORDER:
        if k not in _RULE_AXES:
            other *= axis_sizes[k]

    #: 规则无关维取各自域的第一个值 —— 只要规则不读它们，取值无所谓。
    base = {k: AXIS_DOMAIN[k][0] for k in AXIS_ORDER}
    kept = 0
    pruned_by: dict[str, int] = {name: 0 for name in STRUCTURE_RULES}
    for combo in itertools.product(*(AXIS_DOMAIN[k] for k in _RULE_AXES)):
        fields = dict(base)
        fields.update(zip(_RULE_AXES, combo))
        bad = structure_violations(Strategy(**fields))
        if bad:
            for name in bad:
                pruned_by[name] += 1
        else:
            kept += 1

    kept *= other
    for name in pruned_by:
        pruned_by[name] *= other
    return {
        "axis_sizes": axis_sizes,
        "raw_space": raw,
        "valid_space": kept,
        "pruned": raw - kept,
        "pruned_by_rule": pruned_by,
        "prune_frac": (raw - kept) / raw if raw else 0.0,
    }


# --------------------------------------------------------------------------
# 采样与变异
# --------------------------------------------------------------------------


#: 各维度按 `str(value)` 排序后的取值表 —— 与 `Rng.weighted_choice`
#: 内部的 `sorted(zip(...), key=lambda p: str(p[0]))` **完全同一顺序**。
#: `random_strategy` 的权重恒为 1，于是 `weighted_choice` 的累积扫描
#: 等价于在这张排序表上取 `int(u × n)`：一次 `random()`、零排序、零字典。
_UNIFORM_DOMAINS: dict[str, tuple[Any, ...]] = {
    k: tuple(sorted(AXIS_DOMAIN[k], key=str)) for k in AXIS_ORDER
}


def random_strategy(rng: Rng, max_tries: int = 64) -> Strategy:
    """均匀随机抽一条**结构合法**的策略（拒绝采样）。

    ⚠️ 拒绝采样而不是「先抽再修」：修（比如把 `decode_batch` 夹到
    `batch_size`）会**扭曲分布** —— 合法的角落被抽到的概率变高，
    于是「随机基线」不再是均匀随机的，而随机基线正是搜索器的对照组。
    `max_tries` 是保险丝：剪枝率再高也不至于 64 次全失败，
    真失败了说明剪枝规则写错了，此时抛异常比静默返回一条非法策略好。

    ⚠️ 抽样走 `_UNIFORM_DOMAINS` 的索引路径，与原先的
    `rng.weighted_choice(domain, [1.0]*n)` **消耗同样一次 `random()`、
    返回同样的值**：权重全为 1 时，累积阈值就是 `1/n` 的整数倍，
    首个满足 `u·n < k+1` 的 k 正是 `int(u·n)`（排序表上的下标）。
    因此搜索器看到的候选序列逐位不变。
    """
    for _ in range(max_tries):
        s = Strategy(*(_UNIFORM_DOMAINS[k][int(rng.random()
                                              * len(_UNIFORM_DOMAINS[k]))]
                       for k in AXIS_ORDER))
        if is_valid(s):
            return s
    raise RuntimeError(
        f"拒绝采样 {max_tries} 次未命中合法策略 —— 剪枝规则可能过强"
    )


def mutate(rng: Rng, s: Strategy, n_axes: int = 1) -> Strategy:
    """改动 `n_axes` 个维度（进化搜索用）。

    ⚠️ 变异后**必须重新检查结构约束**：把 `continuous` 从 True 改成 False
    会让原来合法的 `prefill_chunk=512` 变得非法。变异算子如果不查，
    非法策略就会流进模拟器，而模拟器对非法组合的行为是**未定义的**
    （它不会报错，只会给出一个没有意义但看起来正常的读数）。
    """
    fields = {k: getattr(s, k) for k in AXIS_ORDER}
    for _ in range(max(1, n_axes)):
        key = AXIS_ORDER[int(rng.random() * len(AXIS_ORDER)) % len(AXIS_ORDER)]
        domain = list(AXIS_DOMAIN[key])
        current = fields[key]
        others = [v for v in domain if v != current]
        if not others:
            continue
        fields[key] = others[int(rng.random() * len(others)) % len(others)]
    cand = Strategy(**fields)
    if is_valid(cand):
        return cand
    # 修一下：把最容易冲突的两个维度拉回一致
    fix = dict(fields)
    if not fix["continuous"]:
        fix["prefill_chunk"] = 0
    if fix["spec_depth"] > 0 and fix["draft_model"] == "none":
        fix["draft_model"] = "tiny"
    if fix["spec_depth"] == 0:
        fix["draft_model"] = "none"
    if fix["decode_batch"] > fix["batch_size"]:
        fix["decode_batch"] = fix["batch_size"]
    cand = Strategy(**fix)
    if is_valid(cand):
        return cand
    # 兜底：退回原策略（保证「变异」不会失败到返回非法值）
    return s


@lru_cache(maxsize=4096)
def _neighbors_of(values: tuple[Any, ...]) -> tuple[Strategy, ...]:
    """`neighbors` 的缓存内核（按维度值元组）。策略冻结 ⇒ 纯函数。"""
    out: list[Strategy] = []
    for i, key in enumerate(AXIS_ORDER):
        for value in AXIS_DOMAIN[key]:
            if value == values[i]:
                continue
            fields = list(values)
            fields[i] = value
            cand = Strategy(*fields)
            if is_valid(cand):
                out.append(cand)
    return tuple(out)


def neighbors(s: Strategy) -> list[Strategy]:
    """单维邻居（`n_axes=1` 的全部可能），顺序确定。

    ⚠️ 贝叶斯搜索器的候选池会**反复**对同一批种子策略取邻居
    （池里每个邻居候选都要从某个种子算一遍）。这里按维度值缓存，
    每次只复制一层外层列表；邻居集合本身是冻结策略，共享安全。
    """
    return list(_neighbors_of(tuple(getattr(s, k) for k in AXIS_ORDER)))


@lru_cache(maxsize=65536)
def _vector_of(values: tuple[Any, ...]) -> tuple[float, ...]:
    """`to_vector` 的缓存内核（按维度值元组）。"""
    vec: list[float] = []
    for key, value in zip(AXIS_ORDER, values):
        domain = AXIS_DOMAIN[key]
        idx = domain.index(value)
        vec.append(idx / max(1, len(domain) - 1))
    return tuple(vec)


def to_vector(s: Strategy) -> list[float]:
    """把策略编成数值向量（贝叶斯搜索器的输入）。

    ⚠️ 类别型维度用**序号**编码，而序号是任意的 —— 于是「`fifo` 与 `sjf`
    的距离」和「`fifo` 与 `class` 的距离」会被算成 1 和 3，
    这是**编码引入的虚假几何**。贝叶斯搜索器必须在报告里
    声明它，否则「模型认为某维不重要」的结论可能只是编码的产物。
    """
    return list(_vector_of(tuple(getattr(s, k) for k in AXIS_ORDER)))


def from_vector(vec: list[float]) -> Strategy:
    """向量解码回策略（取最近的合法值）。"""
    fields: dict[str, Any] = {}
    for key, x in zip(AXIS_ORDER, vec):
        domain = list(AXIS_DOMAIN[key])
        idx = int(round(max(0.0, min(1.0, x)) * (len(domain) - 1)))
        fields[key] = domain[idx]
    s = Strategy(**fields)
    if is_valid(s):
        return s
    if not s.continuous:
        fields["prefill_chunk"] = 0
    if fields["spec_depth"] > 0 and fields["draft_model"] == "none":
        fields["draft_model"] = "tiny"
    if fields["spec_depth"] == 0:
        fields["draft_model"] = "none"
    if fields["decode_batch"] > fields["batch_size"]:
        fields["decode_batch"] = fields["batch_size"]
    return Strategy(**fields)


def axis_labels() -> list[tuple[str, str]]:
    """`(维度名, 人话标签)` —— 报告里用。"""
    return [
        ("batch_size", "批大小上限"),
        ("continuous", "连续批处理"),
        ("prefill_chunk", "Prefill 分块"),
        ("decode_batch", "解码批上限"),
        ("priority", "优先级策略"),
        ("max_wait_ms", "最大排队等待"),
        ("kv_budget_mb", "KV 预算 (MB)"),
        ("spec_depth", "投机深度"),
        ("draft_model", "草稿模型"),
        ("admission", "准入策略"),
    ]
