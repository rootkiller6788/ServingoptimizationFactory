"""图：内联 SVG，**零依赖**。

⚠️ 为什么手写 SVG 而不是引 matplotlib：本项目的硬约束是
**零第三方依赖**（`requirements.txt` 里除注释外没有内容）。
一张图不值得破例 —— 一旦破例，「零依赖」这条声明就要加一句
「除绘图外」，而那种限定条件在报告里会被读漏。

⚠️ **配色跟随浅色主题**：背景浅、文字深。深色背景配深色文字
在产物里是「一张看起来正常的空图」—— 它不报错，只是什么都看不见。

⚠️ 图里的数字**不是 claim**。图是给人看的，不是给核对用的；
但图的**输入**来自 `out/` 里的产物（由 `pipeline` 传入），
所以它和报告同源。这一点在 README 里写明。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from . import emit
from .schema import objectives_of

#: 浅色主题
BG = "#ffffff"
PANEL = "#f6f7f9"
INK = "#1f2328"
MUTED = "#6b7280"
GRID = "#e3e6ea"
AXIS = "#c3c9d2"
C_OK = "#2f7d5d"      # 可行
C_BAD = "#c26a6a"     # 不可行
C_FRONT = "#2f6fd0"   # 前沿
C_KNEE = "#c08a2e"    # 膝点
SERIES = ("#2f6fd0", "#2f7d5d", "#8a5cd0", "#c08a2e")

FIGURES: dict[str, str] = {
    "frontier": "out/figures/frontier.svg",
    "ladder": "out/figures/ladder.svg",
    "searchers": "out/figures/searchers.svg",
    "adaptive": "out/figures/adaptive.svg",
}


def _esc(s: Any) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def _svg(w: int, h: int, body: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" '
            f'height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="system-ui,-apple-system,Segoe UI,sans-serif">'
            f'<rect width="{w}" height="{h}" fill="{BG}"/>{body}</svg>\n')


def _txt(x: float, y: float, s: Any, size: int = 12, fill: str = INK,
         anchor: str = "start", weight: str = "normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">'
            f'{_esc(s)}</text>')


def _panel(x: float, y: float, w: float, h: float, title: str) -> str:
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="6" fill="{PANEL}" stroke="{GRID}"/>'
            + _txt(x + 10, y + 18, title, 12, MUTED, weight="600"))


def _scatter(x0: float, y0: float, w: float, h: float,
             pts: Sequence[tuple[float, float, str, str]],
             xlabel: str, ylabel: str) -> str:
    """在给定矩形里画散点。`pts` 是 `(x, y, 颜色, 半径类)`。"""
    if not pts:
        return _txt(x0 + w / 2, y0 + h / 2, "（无数据）", 12, MUTED, "middle")
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    lo_x, hi_x = min(xs), max(xs)
    lo_y, hi_y = min(ys), max(ys)
    if hi_x <= lo_x:
        hi_x = lo_x + 1.0
    if hi_y <= lo_y:
        hi_y = lo_y + 1.0
    pad = 28.0
    out: list[str] = []
    for i in range(5):
        gy = y0 + pad + (h - 2 * pad) * i / 4
        out.append(f'<line x1="{x0+pad:.1f}" y1="{gy:.1f}" '
                   f'x2="{x0+w-pad:.1f}" y2="{gy:.1f}" stroke="{GRID}"/>')
    out.append(f'<line x1="{x0+pad:.1f}" y1="{y0+h-pad:.1f}" '
               f'x2="{x0+w-pad:.1f}" y2="{y0+h-pad:.1f}" stroke="{AXIS}"/>')
    out.append(f'<line x1="{x0+pad:.1f}" y1="{y0+pad:.1f}" '
               f'x2="{x0+pad:.1f}" y2="{y0+h-pad:.1f}" stroke="{AXIS}"/>')

    def sx(v: float) -> float:
        return x0 + pad + (v - lo_x) / (hi_x - lo_x) * (w - 2 * pad)

    def sy(v: float) -> float:
        return y0 + h - pad - (v - lo_y) / (hi_y - lo_y) * (h - 2 * pad)

    for x, y, color, kind in pts:
        r = 4.0 if kind == "front" else (5.0 if kind == "knee" else 2.6)
        stroke = INK if kind == "knee" else "none"
        out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{r}" '
                   f'fill="{color}" stroke="{stroke}" stroke-width="1"/>')
    out.append(_txt(x0 + w - pad, y0 + h - 8, f"{hi_x:.4g}", 10, MUTED, "end"))
    out.append(_txt(x0 + pad, y0 + h - 8, f"{lo_x:.4g}", 10, MUTED))
    out.append(_txt(x0 + pad - 4, y0 + pad + 4, f"{hi_y:.4g}", 10, MUTED,
                    "end"))
    out.append(_txt(x0 + pad - 4, y0 + h - pad, f"{lo_y:.4g}", 10, MUTED,
                    "end"))
    out.append(_txt(x0 + w / 2, y0 + h - 8, xlabel, 11, MUTED, "middle"))
    out.append(f'<text x="{x0+12:.1f}" y="{y0+h/2:.1f}" font-size="11" '
               f'fill="{MUTED}" text-anchor="middle" '
               f'transform="rotate(-90 {x0+12:.1f} {y0+h/2:.1f})">'
               f'{_esc(ylabel)}</text>')
    return "".join(out)


def frontier_svg(frontier: Sequence[Any], trials: Sequence[Any],
                 knee_sid: str) -> str:
    """三张 2D 投影：吞吐-P99 / 吞吐-显存 / P99-显存。"""
    pts_ok: list[tuple[float, float]] = []
    pts_bad: list[tuple[float, float]] = []
    front: list[tuple[float, float]] = []
    knee: tuple[float, float] | None = None
    for t in trials:
        m = t.metrics
        p = (m.throughput_tps, m.p99_e2e_ms)
        (pts_ok if t.feasible else pts_bad).append(p)
    for t in frontier:
        front.append((t.metrics.throughput_tps, t.metrics.p99_e2e_ms))
        if t.strategy.sid == knee_sid:
            knee = (t.metrics.throughput_tps, t.metrics.p99_e2e_ms)

    w, h = 960, 340
    body = [_panel(10, 30, 300, 290, "吞吐 ↑  vs  P99 ↓")]
    sc = [(x, -y, C_OK, "ok") for x, y in pts_ok]
    sc += [(x, -y, C_BAD, "bad") for x, y in pts_bad]
    sc += [(x, -y, C_FRONT, "front") for x, y in front]
    if knee:
        sc.append((knee[0], -knee[1], C_KNEE, "knee"))
    body.append(_scatter(10, 30, 300, 290, sc, "throughput (tok/s)",
                         "p99 e2e (ms)"))

    body.append(_panel(330, 30, 300, 290, "吞吐 ↑  vs  显存 ↓"))
    sc2 = [(t.metrics.throughput_tps, -t.metrics.vram_peak_mb,
            C_OK if t.feasible else C_BAD,
            "ok" if t.feasible else "bad") for t in trials]
    sc2 += [(t.metrics.throughput_tps, -t.metrics.vram_peak_mb, C_FRONT,
             "front") for t in frontier]
    body.append(_scatter(330, 30, 300, 290, sc2, "throughput (tok/s)",
                         "vram (MB)"))

    body.append(_panel(650, 30, 300, 290, "P99 ↓  vs  显存 ↓"))
    sc3 = [(t.metrics.p99_e2e_ms, -t.metrics.vram_peak_mb,
            C_OK if t.feasible else C_BAD,
            "ok" if t.feasible else "bad") for t in trials]
    sc3 += [(t.metrics.p99_e2e_ms, -t.metrics.vram_peak_mb, C_FRONT, "front")
            for t in frontier]
    body.append(_scatter(650, 30, 300, 290, sc3, "p99 e2e (ms)", "vram (MB)"))

    body.append(_txt(10, 18, "Pareto 前沿（三个目标的 2D 投影）", 14, INK,
                     weight="700"))
    body.append(f'<circle cx="700" cy="18" r="4" fill="{C_OK}"/>')
    body.append(_txt(710, 22, "可行", 11, MUTED))
    body.append(f'<circle cx="752" cy="18" r="4" fill="{C_BAD}"/>')
    body.append(_txt(762, 22, "不可行", 11, MUTED))
    body.append(f'<circle cx="820" cy="18" r="5" fill="{C_FRONT}"/>')
    body.append(_txt(830, 22, "前沿", 11, MUTED))
    body.append(f'<circle cx="876" cy="18" r="5" fill="{C_KNEE}"/>')
    body.append(_txt(886, 22, "推荐", 11, MUTED))
    return _svg(w, h, "".join(body))


def ladder_svg(lad: dict[str, Any]) -> str:
    """两条阶梯：可行点数 vs 放松倍数。"""
    w, h = 960, 300
    body: list[str] = [_txt(10, 18, "约束阶梯：放松一条约束后可行域是否变大",
                            14, INK, weight="700")]
    for idx, (axis, label) in enumerate((("latency_axis", "P99 上限"),
                                         ("vram_axis", "显存上限"))):
        rows = lad.get(axis, [])
        x0 = 20 + idx * 480
        body.append(_panel(x0, 30, 450, 250, f"{label} × factor"))
        if not rows:
            continue
        fs = [r["factor"] for r in rows]
        ns = [r["n_feasible"] for r in rows]
        mx = max(ns) if max(ns) > 0 else 1
        bw = 450 / (len(rows) * 1.6)
        for i, (f, n) in enumerate(zip(fs, ns)):
            bx = x0 + 50 + i * (450 - 70) / max(1, len(rows))
            bh = (n / mx) * 150
            by = 240 - bh
            color = SERIES[idx]
            body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" '
                        f'height="{max(0.0, bh):.1f}" fill="{color}" rx="2"/>')
            body.append(_txt(bx + bw / 2, by - 4, n, 10, INK, "middle"))
            body.append(_txt(bx + bw / 2, 256, f"×{f:g}", 10, MUTED, "middle"))
        body.append(_txt(x0 + 225, 276,
                         f"binding: {'是' if lad.get(axis.replace('axis', 'binding'), False) else '否'}",
                         11, INK, "middle"))
    return _svg(w, h, "".join(body))


def searchers_svg(rows: Sequence[dict[str, Any]]) -> str:
    """搜索器超体积对照。"""
    w, h = 960, 260
    body = [_txt(10, 18, "搜索器对照：共用参考点下的可行前沿超体积", 14, INK,
                 weight="700")]
    body.append(_panel(20, 30, 920, 200, ""))
    if not rows:
        return _svg(w, h, "".join(body))
    mx = max((r["hypervolume"] for r in rows), default=1.0) or 1.0
    bw = 90.0
    for i, r in enumerate(rows):
        bx = 70 + i * 150
        bh = (r["hypervolume"] / mx) * 130
        by = 200 - bh
        body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" '
                    f'height="{max(0.0, bh):.1f}" fill="{SERIES[i % 4]}" '
                    f'rx="3"/>')
        body.append(_txt(bx + bw / 2, by - 6, f"{r['hypervolume']:.4g}", 11,
                         INK, "middle"))
        body.append(_txt(bx + bw / 2, 216, r["searcher"], 11, INK, "middle"))
        body.append(_txt(bx + bw / 2, 232,
                         f"可行 {r['n_feasible']} / 前沿 {r['n_frontier']}",
                         10, MUTED, "middle"))
    return _svg(w, h, "".join(body))


def adaptive_svg(ad: dict[str, Any]) -> str:
    """闭环对照：P99 差（越负越好）与吞吐差。"""
    w, h = 960, 280
    body = [_txt(10, 18, "闭环对照：自适应 vs 固定（同一批请求，只压到达时间）",
                 14, INK, weight="700")]
    body.append(_panel(20, 30, 920, 220, ""))
    cmps = [c for c in ad.get("comparisons", [])
            if c.get("p99_delta_pct") is not None
            and c.get("throughput_delta_pct") is not None]
    if not cmps:
        body.append(_txt(480, 150, "（未运行，或相对变化算不出来）", 12, MUTED,
                         "middle"))
        return _svg(w, h, "".join(body))
    n = len(cmps)
    zero = 150.0
    body.append(f'<line x1="60" y1="{zero}" x2="930" y2="{zero}" '
                f'stroke="{AXIS}"/>')
    p99s = [c["p99_delta_pct"] for c in cmps]
    thr = [c["throughput_delta_pct"] for c in cmps]
    mx = max([abs(v) for v in p99s + thr] + [1.0])
    for i, c in enumerate(cmps):
        cx = 60 + (i + 0.5) * (870 / n)
        for series, val, color, dx in ((0, c["p99_delta_pct"], SERIES[0], -14),
                                       (1, c["throughput_delta_pct"],
                                        SERIES[1], 14)):
            bh = (val / mx) * 90
            body.append(f'<rect x="{cx+dx-13:.1f}" '
                        f'y="{min(zero, zero-bh):.1f}" width="26" '
                        f'height="{abs(bh):.1f}" fill="{color}" rx="2"/>')
            body.append(_txt(cx + dx, min(zero, zero - bh) - 5,
                             f"{val:+.1f}%", 9, INK, "middle"))
        body.append(_txt(cx, zero + 16,
                         f"{c['scenario']}\n({c.get('base','')})".split("\n")[0],
                         10, MUTED, "middle"))
        body.append(_txt(cx, zero + 28, c.get("base", ""), 9, MUTED, "middle"))
    body.append(f'<circle cx="70" cy="242" r="4" fill="{SERIES[0]}"/>')
    body.append(_txt(80, 246, "P99 差（负 = 自适应更好）", 11, MUTED))
    body.append(f'<circle cx="300" cy="242" r="4" fill="{SERIES[1]}"/>')
    body.append(_txt(310, 246, "吞吐差", 11, MUTED))
    body.append(_txt(480, 246, f"策略切换 {ad.get('n_switches', 0)} 次 "
                                f"（为 0 ⇒ 闭环没动过）", 11, INK, "middle"))
    return _svg(w, h, "".join(body))


def emit_all(frontier: Sequence[Any], trials: Sequence[Any],
             lad: dict[str, Any], ad: dict[str, Any],
             search_rows: Sequence[dict[str, Any]],
             cfg: dict[str, Any]) -> dict[str, str]:
    """写出全部图，返回 `名字 → 相对路径`。"""
    fsum = {}
    if frontier:
        from . import pareto
        fsum = pareto.frontier_summary(frontier, [0.0, 0.0, 0.0])
    knee = fsum.get("knee_sid", "")
    emit.write_text(FIGURES["frontier"], frontier_svg(frontier, trials, knee))
    emit.write_text(FIGURES["ladder"], ladder_svg(lad))
    emit.write_text(FIGURES["searchers"], searchers_svg(search_rows))
    emit.write_text(FIGURES["adaptive"], adaptive_svg(ad))
    return dict(FIGURES)
