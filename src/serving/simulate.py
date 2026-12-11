"""离散事件模拟：**真的按时间推进**。

⚠️ 为什么必须是离散事件，而不是像 `L7-inferencefactory` 那样用稳态排队论：
因为**调度的差异只在时间维度上才看得见**。「连续批处理比静态批好多少」
这个问题的答案藏在「新请求能不能插进正在跑的批里」——
那是一个**时刻**上的决策，不是长期平均能表达的。用解析公式算，
只能把「连续批处理」写成一个乘在服务时间上的系数，
而那个系数**正是我们想测的东西**，不能当输入。

模拟的骨架（每一步 = 一次前向）：

```
1. 到达：arrival <= t 的请求进队列
2. 超时：等待超过 max_wait_ms 的请求被拒绝
3. 准入：按 admission 策略决定谁能进（受 KV 预算限制）
4. 组批：连续批（每步重组）或静态批（一批跑到底）
5. 执行：prefill（可分块）与 decode（可投机）在同一批里
6. 推进：t += step_s
7. 结算：生成 token、完成释放、记录
```

⚠️ **两条边界，刻意不越：**

1. **不做抢占（preemption）**。KV 不够时，本项目的行为是
   「推迟准入」与「停滞 decode」，**不是**「把某个请求的 KV 换出去」。
   换出/驱逐是 `KVCacheFactory` 的领域，这里只消费「我有多少 KV 预算」
   这个数。硬做抢占会让两个项目的边界糊掉，而 README 第七节
   明确要求边界清晰。
2. **不做分页**。KV 按 token 线性计费，没有块内碎片、没有页表。
   同样是 KVCacheFactory 的事。

⚠️ **KV 背压是本项目真实会发生的现象**：准入时按 `prompt_len` 检查
（调度器**不知道**请求还要生成多少 token —— 这是真实的），
于是 decode 过程中 KV 会继续长，长到预算上限时**请求会被卡住**。
这个「卡住」是读数，不是 bug。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

from . import model as M
from .schema import Request, ReqOutcome, Step, Strategy, Trace

#: 浮点比较的容差（到达时间判等用）
EPS = 1e-12

#: 步数保险丝：`200 × n_requests`。正常模拟远低于它（每步至少服务一个请求的
#: 一个 token），撞上它说明「某个请求永远无法推进」—— 那是模型 bug，
#: 应当抛异常而不是静默跑满预算。
MAX_STEPS_PER_REQ = 200


class Controller(Protocol):
    """在线控制器接口（固定策略传 `None` 即可）。

    自适应调度器实现这个协议：每步结束时 `observe` 看读数，
    下一步开始时 `current` 给出当前生效的参数。
    """

    def observe(self, info: dict[str, Any]) -> None: ...
    def current(self) -> dict[str, Any]: ...


@dataclass(slots=True)
class _Run:
    """一个已准入请求的运行时状态。"""

    req: Request
    prompt_left: int
    generated: int = 0
    ttft_s: float | None = None
    admitted_s: float = 0.0

    def kv_tokens(self) -> int:
        """已写入 KV 的 token 数 = 已 prefill + 已生成。"""
        return (self.req.prompt_len - self.prompt_left) + self.generated


@dataclass(slots=True)
class _Sim:
    """模拟的全部可变状态。包成一个对象，避免十几个局部变量乱飞。"""

    strategy: Strategy
    reqs: list[Request]
    hw: M.HardwareSpec
    mspec: M.ModelSpec
    dv: M.Derived
    capacity_tokens: int

    t: float = 0.0
    idx: int = 0
    queue: list[Request] = field(default_factory=list)
    #: 队列是否仍按当前策略的排序键有序。只有**追加新到达**会破坏它；
    #: `_admit` 里淘汰元素、`_reject_expired` 里过滤都保持相对顺序。
    #: 没有新到达的步里重新 sort 一遍是纯浪费 —— 而 `_admit` 每步都跑。
    queue_sorted: bool = True
    active: list[_Run] = field(default_factory=list)
    static_batch: list[_Run] | None = None

    kv_peak: int = 0
    vram_peak: float = 0.0

    steps: list[Step] = field(default_factory=list)
    outcomes: list[ReqOutcome] = field(default_factory=list)
    switches: list[dict[str, Any]] = field(default_factory=list)

    n_admission_blocked: int = 0
    n_decode_stalled: int = 0
    n_rejected: int = 0
    n_overflow: int = 0
    #: ---- 增量维护的 KV 两本账 ----------------------------------------
    #: `kv_actual` = Σ `r.kv_tokens()`（已写入 KV 的 token）
    #: `kv_committed` = Σ `prompt + output`（已承诺的 KV）
    #:
    #: ⚠️ 这两个量原先每步被 `_actual_tokens` / `_committed_tokens` 重算
    #: 多次，每次都是 O(active) 求和。一次模拟有上万步，而它们只在
    #: 「准入 / 结算 / 回收」三个时刻变化 —— 在变化点增量更新，
    #: 读取时就是 O(1)。token 都是整数，加减**精确无舍入**，
    #: 所以读数与逐次求和逐位相同。
    kv_actual: int = 0
    kv_committed: int = 0
    n_prefill_steps: int = 0
    n_decode_steps: int = 0
    n_mixed_steps: int = 0
    n_idle_steps: int = 0
    sum_batch: int = 0
    #: 连续空转步数 —— 只用来定位死锁，不进任何产物
    idle_streak: int = 0
    #: 上一步完成的请求的端到端延迟（秒）—— 在线控制器的反馈信号。
    #: ⚠️ 用**上一步**而不是本步：本步的完成要等算完才知道，
    #: 而决策必须在算之前做。这个一步延迟是真实的（在线系统
    #: 也只能根据已观测的过去做决策），但它是控制器的一个**固有滞后**，
    #: 报告里必须承认 —— 否则「自适应没赢」会被误判成算法问题。
    pending_lat: list[float] = field(default_factory=list)

    def sort_key(self, r: Request) -> tuple:
        """队列排序键 —— 由 `priority` 维度决定。

        ⚠️ 每个键**都必须以 `rid` 收尾**。少了它，两条完全同键的请求
        会按 `list` 的插入顺序排 —— 而插入顺序取决于到达顺序，
        在到达时间相同时（浮点舍入）就变成实现细节。
        """
        p = self.strategy.priority
        if p == "sjf":
            return (r.output_len, r.arrival_s, r.rid)
        if p == "srpt":
            return (r.output_len, r.arrival_s, r.rid)
        if p == "class":
            return (r.priority, r.arrival_s, r.rid)
        return (r.arrival_s, r.rid)


def _committed_tokens(sim: "_Sim") -> int:
    """已**承诺**的 KV 总量（每个 active 请求按 `prompt + output` 全额预留）。

    ⚠️ 为什么按 `prompt_len + output_len` 预留，而不是只按 `prompt_len`：
    真实系统里**用户请求会带 `max_tokens`**，所以调度器确实知道输出上限 ——
    这不是作弊，是接口约定。而只按 prompt 预留会导致一个**死锁**：
    若干请求各占一部分 KV 并开始 decode，KV 逐渐涨满，
    然后所有请求的 decode 都被卡住，谁也不完成、谁也不能释放。
    这个死锁在第一次冒烟测试里就撞上了（被 `MAX_STEPS_PER_REQ` 抓到）。
    """
    return sum(r.req.prompt_len + r.req.output_len for r in sim.active)


def _actual_tokens(sim: "_Sim") -> int:
    """**实际**驻留的 KV token 数（已 prefill + 已生成）。"""
    return sum(r.kv_tokens() for r in sim.active)


def _retire_done(sim: "_Sim", t_done: float) -> list["_Run"]:
    """回收已完成的请求。返回被回收的列表。

    ⚠️ 这个函数必须能在**循环的多个位置**调用，而不只是步尾。
    第一次冒烟测试里它是内联在步尾的，结果撞上一个死锁：
    当 `_plan_step` 返回空（所有 active 都已完成、但还没被回收）时，
    代码走「空转步」分支 `continue`，而回收在 `continue` **之后** ——
    于是那些已完成的请求永远不被回收，每一步都在空转，模拟永不终止。
    抽成独立函数、在循环开头也调一次，从结构上消掉这类顺序依赖。

    ⚠️ 这个函数**每步被调用两次**，而绝大多数调用里没有任何请求完成。
    这里用惰性列表：第一次真的发现完成项时才分配，空 active 直接返回。
    回收顺序与逐项行为保持不变。
    """
    if not sim.active:
        return []
    done: list["_Run"] | None = None
    for r in sim.active:
        if r.prompt_left == 0 and r.generated >= r.req.output_len:
            if done is None:
                done = []
            done.append(r)
    if done is None:
        return []
    for r in done:
        sim.active.remove(r)
        #: 回收时把这两个请求从两本 KV 账里扣掉（token 为整数，精确）
        sim.kv_actual -= r.kv_tokens()
        sim.kv_committed -= r.req.prompt_len + r.req.output_len
        sim.outcomes.append(ReqOutcome(
            rid=r.req.rid, ttft_s=r.ttft_s, finish_s=t_done,
            output_tokens=min(r.generated, r.req.output_len),
            preempted=0, rejected=False, _arrival=r.req.arrival_s,
        ))
    if done and sim.static_batch is not None:
        sim.static_batch = [r for r in sim.static_batch if r in sim.active]
        if not sim.static_batch:
            sim.static_batch = None
    return done


def _admit(sim: "_Sim", budget_frac: float = 1.0,
           batch_cap: int | None = None) -> list["_Run"]:
    """准入：从队列里挑出能进的请求。返回新准入的 `_Run` 列表。

    `budget_frac` 给 `kv_aware` 策略与在线控制器用：要求准入后
    「已承诺」不超过 `capacity × budget_frac`，留出余量。

    ⚠️ `batch_cap` **必须由调用方传入在线控制器的当前值**。
    第一版这里直接读 `strategy.batch_size`，于是控制器的
    `batch_size` 对**准入完全无效** —— 它只影响 `_plan_step` 里
    prefill 的剩余位置数。产物里表现为一个很隐蔽的谎话：
    切换日志写着「batch 16 → 32」，而吞吐逐位不变（实测如此），
    因为真正决定并发数的那个地方根本没看这个值。
    控制器报告了一个它并没有做出的改变 —— 这比控制器无效更糟。

    `batch_cap=None` 时退回策略自带的 `batch_size`（不传控制器的路径）。

    ⚠️ 两类拒绝在这里分开记：
    - `n_overflow`：**单条请求就装不下**（`prompt + output > 容量`）。
      这是**永久**拒绝 —— 它等多久都进不来，必须当场拒掉，
      否则它会永远留在队列里让模拟不终止。
    - `n_admission_blocked`：**暂时**装不下（别人占着）。留在队列等。
    """
    if not sim.queue:
        return []

    strategy = sim.strategy
    cap = int(strategy.batch_size if batch_cap is None else batch_cap)
    admitted: list[_Run] = []
    limit = int(sim.capacity_tokens * budget_frac)
    if not sim.queue_sorted:
        sim.queue.sort(key=sim.sort_key)
        sim.queue_sorted = True

    committed = sim.kv_committed
    rest: list[Request] = []

    for req in sim.queue:
        need = req.prompt_len + req.output_len
        if need > sim.capacity_tokens:
            # 永久拒绝：这条请求在任何策略下都跑不了
            sim.outcomes.append(ReqOutcome(
                rid=req.rid, ttft_s=None, finish_s=None, output_tokens=0,
                preempted=0, rejected=True, _arrival=req.arrival_s,
            ))
            sim.n_overflow += 1
            continue
        if len(admitted) >= cap:
            rest.append(req)
            continue
        if committed + need > limit:
            sim.n_admission_blocked += 1
            rest.append(req)
            continue
        admitted.append(_Run(req=req, prompt_left=req.prompt_len,
                             admitted_s=sim.t))
        committed += need

    sim.queue = rest
    sim.active.extend(admitted)
    sim.kv_committed = committed
    return admitted


def _reject_expired(sim: _Sim) -> None:
    """排队超过 `max_wait_ms` 的请求被拒绝（超时丢弃）。

    ⚠️ 绝大多数步里**一条都不会过期**，而原实现每步都分配一个 `keep`
    列表并把整个队列复制一遍。这里改成「惰性复制」：只有真的出现过期时
    才复制一次前缀；没有过期就零分配。语义（队列顺序、outcome 顺序、
    计数）与逐条复制完全一致。
    """
    if not sim.queue:
        return
    limit_s = sim.strategy.max_wait_ms / 1000.0
    if not math.isfinite(limit_s) or limit_s >= 1e6:
        return
    keep: list[Request] | None = None
    for i, req in enumerate(sim.queue):
        if sim.t - req.arrival_s > limit_s + EPS:
            if keep is None:
                keep = sim.queue[:i]
            sim.outcomes.append(ReqOutcome(
                rid=req.rid, ttft_s=None, finish_s=None, output_tokens=0,
                preempted=0, rejected=True, _arrival=req.arrival_s,
            ))
            sim.n_rejected += 1
        elif keep is not None:
            keep.append(req)
    if keep is not None:
        sim.queue = keep


def _plan_step(sim: "_Sim", params: dict[str, Any]
               ) -> tuple[list[tuple["_Run", int]], list["_Run"]]:
    """决定这一步做哪些 prefill（各推进多少 token）、哪些 decode。

    返回 `(prefilling, decoding)`，`prefilling` 是 `[(run, take), ...]`。

    ⚠️ **`prefill_chunk` 的语义是「每步 prefill 的 token 预算」**，
    不是「单个请求的 prompt 分几块」。两者看着像，行为差很远：
    前者限制的是**一步的算力开销**，因此保护了同批 decode 的 TPOT；
    后者只是把同一个请求的 prefill 拆到多步，**一步之内的总量不受控**。
    诊断脚本实测过：按「单请求分块」解释时，一步 8 个新请求要
    prefill 3368 个 token，混批步平均 **558 ms** —— decode 被彻底拖死。
    真实系统里对应的是 vLLM 的 `max_num_batched_tokens`，它存在的原因
    就是「一步 prefill 太多 token 会把 decode 卡住」。

    ⚠️ decode 优先于 prefill：`decode_batch` 先占位，剩下的位置才给 prefill。
    这直接决定 TTFT 与 TPOT 的取舍 —— 反过来的话，新请求进得快，
    但已经在跑的请求每步都被拖慢。
    """
    batch_cap = int(params["batch_size"])
    decode_cap = int(params["decode_batch"])
    chunk = int(params["prefill_chunk"])

    needs_prefill = [r for r in sim.active if r.prompt_left > 0]
    can_decode = [r for r in sim.active if r.prompt_left == 0
                  and r.generated < r.req.output_len]

    decoding = can_decode[:decode_cap]
    room = max(0, batch_cap - len(decoding))

    budget = chunk if chunk > 0 else 10 ** 12
    prefilling: list[tuple[_Run, int]] = []
    used = 0
    for r in needs_prefill[:room]:
        take = r.prompt_left if chunk <= 0 else min(r.prompt_left,
                                                    max(0, budget - used))
        if take <= 0:
            break
        prefilling.append((r, take))
        used += take
    return prefilling, decoding


def _step_cost(sim: "_Sim", prefilling: list[tuple["_Run", int]],
               decoding: list["_Run"], spec: M.SpecCost
               ) -> tuple[float, int, int]:
    """算这一步的耗时与产出的 token 数。

    返回 `(step_s, n_prefill_tokens, n_decode_tokens)`。

    ⚠️ prefill 与 decode 在**同一次前向**里完成，所以耗时取 `max` 而不是
    相加 —— 相加会把「混合批」算成两倍成本，于是「分块 prefill 与 decode
    混批」这个策略永远显得更差，而那恰恰是它想展示的能力。
    共享一次 launch 也是同一个道理。
    """
    hw = sim.hw
    dv = sim.dv

    n_pre = sum(take for _r, take in prefilling)
    n_dec_rounds = len(decoding)
    #: `spec` 是 `(draft, depth)` 的成本常量，单次模拟内不变，由调用方
    #: 预计算。逐位等价于原先每步重走一遍 `speculative_token_s`。
    kv_now = sim.kv_actual

    pre_part = 0.0
    if n_pre > 0:
        pre_part = M.prefill_s(hw, sim.mspec, dv, n_pre, batch=len(prefilling))
    dec_part = 0.0
    if n_dec_rounds > 0:
        # ⚠️ `speculative_token_s` 返回的是**每个 token** 的期望耗时，
        # 而这一步（一轮投机）的产出是 `n_dec_rounds × accepted` 个 token。
        # 直接拿每-token 时间当步时间，会把投机解码的吞吐高估 `accepted` 倍
        # （2 倍上下）—— 正好是一个能让「投机深度越大越好」的假结论
        # 冒出来的偏差。所以这里必须乘回 `accepted`，还原成一轮的时间。
        per_tok = spec.per_token_s(n_dec_rounds, kv_now)
        dec_part = per_tok * max(1.0, spec.accepted)

    base = hw.launch_s
    if n_pre > 0 and n_dec_rounds > 0:
        step_s = base + max(pre_part - base, dec_part - base)
    else:
        step_s = max(pre_part, dec_part)
    step_s = max(step_s, 1e-9)

    return step_s, n_pre, int(round(n_dec_rounds * spec.accepted))


def simulate(strategy: Strategy, reqs: list[Request],
             hw: M.HardwareSpec, mspec: M.ModelSpec, dv: M.Derived,
             cfg: dict[str, Any],
             controller: Controller | None = None) -> Trace:
    """跑一次模拟。**确定**：同一 `(strategy, reqs, hw, model)` 逐位相同。"""
    capacity = M.kv_capacity_tokens(hw, dv, strategy.kv_budget_mb,
                                    strategy.draft_model)
    sim = _Sim(strategy=strategy, reqs=reqs, hw=hw, mspec=mspec, dv=dv,
               capacity_tokens=capacity)
    #: 不随调度变化的那部分显存（权重 + 框架 + 草稿权重）。它在整个模拟里
    #: 是常量，但 `vram_bytes` 每一步都会把它重算一遍 —— 那意味着每步多走
    #: 两条函数链、其中一条还要查 `DRAFT_SPECS`。提到循环外，逐位不变。
    static_vram = M.static_vram_bytes(hw, dv, strategy.draft_model)
    kv_bytes_per_token = dv.kv_bytes_per_token
    act_bytes_per_req = hw.activation_bytes_per_req
    sim.vram_peak = M.vram_bytes(hw, dv, 0, 0, strategy.draft_model)

    max_steps = MAX_STEPS_PER_REQ * max(1, len(reqs))
    static = not strategy.continuous
    live_params: dict[str, Any] = {
        "batch_size": strategy.batch_size,
        "decode_batch": strategy.decode_batch,
        "prefill_chunk": strategy.prefill_chunk,
        "spec_depth": strategy.spec_depth,
        "draft_model": strategy.draft_model,
        "kv_budget_mb": strategy.kv_budget_mb,
    }
    #: 投机深度与草稿模型在单次模拟里是常量（控制器只动 `prefill_chunk`），
    #: 所以投机成本的全部常量只算一次。原先每步都要重走
    #: speculative_token_s → draft_step_s / decode_step_s → _roofline
    #: 三层调用，并查 `DRAFT_SPECS`。
    spec = M.spec_cost(hw, mspec, dv, strategy.draft_model,
                       strategy.spec_depth)
    accepted_int = int(round(spec.accepted))

    for _step_i in range(max_steps):
        # ---- 1. 到达 -------------------------------------------------
        while sim.idx < len(reqs) and reqs[sim.idx].arrival_s <= sim.t + EPS:
            sim.queue.append(reqs[sim.idx])
            sim.idx += 1
            sim.queue_sorted = False

        # ---- 1b. 回收已完成的（必须在组批之前）----------------------
        # ⚠️ 这一步不能省、也不能只放在步尾：`_plan_step` 看到的是
        # `sim.active`，里面若残留已完成的请求，会让「本轮无事可做」
        # 被误判成「系统卡住」，然后走空转分支 `continue` —— 而死锁
        # 就是这么来的（第一次冒烟测试的第二个 bug）。
        _retire_done(sim, sim.t)

        # ---- 2. 超时拒绝 ---------------------------------------------
        _reject_expired(sim)

        # ---- 3. 全空：跳到下一个到达（记一个 idle 步）----------------
        if not sim.queue and not sim.active:
            if sim.idx >= len(reqs):
                break
            t_next = reqs[sim.idx].arrival_s
            gap_s = max(0.0, t_next - sim.t)
            sim.steps.append(Step(t_s=sim.t, kind="idle", batch=0,
                                  kv_tokens=sim.kv_actual,
                                  us=gap_s * 1e6))
            sim.n_idle_steps += 1
            sim.t = t_next
            continue

        # ---- 4. 在线控制器：先按读数调参，再准入 ---------------------
        if controller is not None:
            controller.observe({
                "t_s": sim.t,
                "queue_len": len(sim.queue),
                "n_active": len(sim.active),
                "kv_used": sim.kv_actual,
                "kv_capacity": sim.capacity_tokens,
                "n_done": len(sim.outcomes),
                "n_stalled": sim.n_decode_stalled,
                "completed_latency_s": sim.pending_lat,
            })
            live_params = controller.current()
            if live_params.get("_switched"):
                sim.switches.append({
                    "t_s": sim.t,
                    "batch_size": live_params["batch_size"],
                    "reason": live_params.get("_reason", ""),
                })

        # ---- 5. 准入 -------------------------------------------------
        # 控制器的准入系数与策略自带的准入规则**取更严的那个**
        budget_frac = float(live_params.get("admission_frac", 1.0))
        # ⚠️ **active 为空时不留余量**。留余量的意义是「给正在跑的请求
        # 留出继续 decode 的空间」；没有正在跑的请求时，留余量只会让
        # 那些「比 limit 大、比 capacity 小」的请求**永久**卡在队列里 ——
        # 第一次冒烟测试的死锁就是它：`wait_aware` 把上限压到 90%，
        # 而队列里那个请求正好落在 90%~100% 这段死区，进不来也拒不掉，
        # 同时 `continue` 不推进时间，连超时都触发不了。
        if not sim.active:
            budget_frac = 1.0
        elif strategy.admission == "kv_aware":
            budget_frac = min(budget_frac, 0.85)
        elif strategy.admission == "wait_aware":
            if sim.queue:
                head = min(sim.queue, key=lambda r: r.arrival_s)
                waited_ms = (sim.t - head.arrival_s) * 1000.0
                relax = 1.0 if waited_ms > 0.5 * strategy.max_wait_ms else 0.9
            else:
                relax = 0.9
            budget_frac = min(budget_frac, relax)
        _admit(sim, budget_frac,
               int(live_params.get("batch_size", strategy.batch_size)))

        # ---- 6. 组批 -------------------------------------------------
        if static:
            if sim.static_batch is None:
                take = min(int(live_params["decode_batch"]),
                           int(live_params["batch_size"]))
                sim.static_batch = sim.active[:take]
            batch_runs = [r for r in sim.static_batch if r in sim.active]
            if not batch_runs:
                sim.static_batch = None
                continue
            # 静态批：prefill 一次性做完（不分块，见 strategy.STRUCTURE_RULES）
            pre_runs = [r for r in batch_runs if r.prompt_left > 0]
            pre_runs = pre_runs[:int(live_params["batch_size"])]
            prefilling = [(r, r.prompt_left) for r in pre_runs]
            decoding = [r for r in batch_runs if r.prompt_left == 0
                        and r.generated < r.req.output_len]
        else:
            prefilling, decoding = _plan_step(sim, live_params)
            # ⚠️ 这里**不能** `continue`。`_plan_step` 返回空且 `active` 也为空，
            # 说明「队列里有请求、但一个都进不来」。直接 `continue` 会让
            # `sim.t` 停在原地 —— 于是等待时间不涨、超时不触发、
            # 准入放宽条件也永远不满足，模拟卡死在同一个时刻上。
            # 让它落到下面的空转步分支：那里会推进时间，把「等待」真的算进去。

        # ---- 7. KV 背压：decode 名额受 KV 剩余量限制 -----------------
        kv_committed = sim.kv_actual
        decoding_ok: list[_Run] = []
        for r in decoding:
            if kv_committed + 1 <= sim.capacity_tokens:
                decoding_ok.append(r)
                kv_committed += 1
            else:
                sim.n_decode_stalled += 1
        decoding = decoding_ok

        # prefill 也受 KV 限制（按本步实际推进的 token 数检查）
        prefilling_ok: list[tuple[_Run, int]] = []
        kv_run = sim.kv_actual
        for r, take in prefilling:
            if kv_run + take <= sim.capacity_tokens:
                prefilling_ok.append((r, take))
                kv_run += take
            else:
                sim.n_admission_blocked += 1
        prefilling = prefilling_ok

        if not prefilling and not decoding:
            # 所有请求都被 KV 卡住：记一个空转步并小幅推进时间，
            # 否则会死循环。这个「空转」本身是 KV 预算过紧的读数。
            sim.idle_streak += 1
            if sim.idle_streak > 4000:
                raise RuntimeError(
                    f"连续 {sim.idle_streak} 步无事可做（策略 {strategy.sid}）：\n"
                    f"  active={len(sim.active)} queue={len(sim.queue)} "
                    f"idx={sim.idx}/{len(reqs)}\n"
                    f"  actual_kv={sim.kv_actual} "
                    f"committed={sim.kv_committed} cap={sim.capacity_tokens}\n"
                    f"  states(prompt_left,generated,out,prompt)="
                    f"{[(r.prompt_left, r.generated, r.req.output_len, r.req.prompt_len) for r in sim.active[:6]]}"
                )
            sim.steps.append(Step(t_s=sim.t, kind="idle", batch=0,
                                  kv_tokens=sim.kv_actual,
                                  us=sim.hw.launch_s * 1e6))
            sim.n_idle_steps += 1
            sim.t += max(sim.hw.launch_s, 1e-4)
            if not sim.active and not sim.queue and sim.idx >= len(reqs):
                break
            continue
        sim.idle_streak = 0

        # ---- 8. 执行一步 ---------------------------------------------
        step_s, n_pre, n_dec = _step_cost(sim, prefilling, decoding, spec)
        t_end = sim.t + step_s

        kind = ("mixed" if prefilling and decoding
                else "prefill" if prefilling else "decode")
        if kind == "prefill":
            sim.n_prefill_steps += 1
        elif kind == "decode":
            sim.n_decode_steps += 1
        else:
            sim.n_mixed_steps += 1
        sim.sum_batch += len(prefilling) + len(decoding)

        # ---- 9. 结算 -------------------------------------------------
        accepted = accepted_int

        for r, take in prefilling:
            r.prompt_left -= take
            sim.kv_actual += take
            if r.prompt_left == 0 and r.ttft_s is None:
                # 首 token 在 prefill 完成的那一刻产出
                r.ttft_s = t_end
                r.generated += 1
                sim.kv_actual += 1

        for r in decoding:
            r.generated += accepted
            sim.kv_actual += accepted
            if r.ttft_s is None:
                r.ttft_s = t_end

        # 完成 / 回收
        done_now = _retire_done(sim, t_end)
        # 在线控制器的反馈信号：本步完成的请求延迟，供**下一步**决策使用
        sim.pending_lat = [t_end - r.req.arrival_s for r in done_now]

        # ---- 10. 记账 -------------------------------------------------
        #: 增量账本在结算与回收后正好等于「剩余 active 的 kv_tokens 之和」。
        kv_now = sim.kv_actual
        sim.kv_peak = max(sim.kv_peak, kv_now)
        #: 与 `M.vram_bytes(hw, dv, kv_now, batch, draft)` 逐位等价：
        #: 静态部分已经提前算好，这里只加上随步变化的 KV 与激活项。
        sim.vram_peak = max(
            sim.vram_peak,
            static_vram + kv_now * kv_bytes_per_token
            + act_bytes_per_req * max(1, len(sim.active)),
        )
        sim.steps.append(Step(t_s=sim.t, kind=kind,
                              batch=len(prefilling) + len(decoding),
                              kv_tokens=kv_now, us=step_s * 1e6,
                              accepted_tokens=n_dec))
        sim.t = t_end

        if not sim.active and not sim.queue and sim.idx >= len(reqs):
            break
    else:
        raise RuntimeError(
            f"模拟超过 {max_steps} 步未结束（策略 {strategy.sid}）\n"
            f"  t={sim.t:.1f} active={len(sim.active)} "
            f"queue={len(sim.queue)} idx={sim.idx}/{len(reqs)}\n"
            f"  actual_kv={sim.kv_actual} "
            f"committed={sim.kv_committed} cap={sim.capacity_tokens}\n"
            f"  done={len(sim.outcomes)} idle={sim.n_idle_steps} "
            f"stall={sim.n_decode_stalled} blk={sim.n_admission_blocked} "
            f"ovf={sim.n_overflow} rej={sim.n_rejected}\n"
            f"  states(prompt_left,gen,out,prompt,has_ttft)="
            f"{[(r.prompt_left, r.generated, r.req.output_len, r.req.prompt_len, r.ttft_s is not None) for r in sim.active[:6]]}"
        )

    # 未完成的请求（只可能出现在 KV 长期不足的极端策略上）
    for r in sim.active:
        sim.outcomes.append(ReqOutcome(
            rid=r.req.rid, ttft_s=r.ttft_s, finish_s=None,
            output_tokens=r.generated, preempted=0, rejected=True,
            _arrival=r.req.arrival_s,
        ))

    makespan = max((o.finish_s for o in sim.outcomes
                    if o.finish_s is not None), default=0.0)
    return Trace(
        sid=strategy.sid, n_requests=len(reqs),
        steps=sim.steps, outcomes=sim.outcomes,
        vram_peak_bytes=sim.vram_peak, kv_peak_tokens=sim.kv_peak,
        makespan_s=makespan, policy_switches=sim.switches,
        n_admission_blocked=sim.n_admission_blocked,
        n_decode_stalled=sim.n_decode_stalled,
        n_overflow=sim.n_overflow,
    )


def trace_extras(trace: Trace) -> dict[str, int]:
    """Trace 里那些**不进 `Metrics` 但报告要用**的计数。

    ⚠️ 分开返回而不是塞进 `Metrics`：`Metrics` 是**目标与约束的来源**，
    它的每个字段都会被搜索器/可行性判定读到。把「空转步数」这类
    诊断量塞进去，会让「哪些数参与了决策」变得含混。
    """
    kinds: dict[str, int] = {}
    for s in trace.steps:
        kinds[s.kind] = kinds.get(s.kind, 0) + 1
    return {
        "n_steps": len(trace.steps),
        "n_idle_steps": kinds.get("idle", 0),
        "n_prefill_steps": kinds.get("prefill", 0),
        "n_decode_steps": kinds.get("decode", 0),
        "n_mixed_steps": kinds.get("mixed", 0),
        "n_policy_switches": len(trace.policy_switches),
    }
