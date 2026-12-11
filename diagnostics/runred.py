"""一次性脚本（跑完即弃）：用缩减预算跑**整条**流水线，只为快速暴露错误。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, pipeline  # noqa: E402


def main() -> int:
    over = {
        "search": {"budget": 60, "init_points": 16},
        "workload": {"n_requests": 300},
    }
    cfg = config.load_config(overrides=over)
    t0 = time.perf_counter()
    out = pipeline.run(cfg)
    print(f"elapsed {time.perf_counter() - t0:.1f}s")
    print(f"ok={out['ok']} trials={out['n_trials']} feasible={out['n_feasible']} "
          f"frontier={out['n_frontier']} rec={out['recommended_sid']}")
    acc = out["acceptance"]
    print(f"门槛 {acc['n_passed']}/{acc['n_checks']}")
    for c in acc["checks"]:
        flag = "OK " if c["passed"] else "FAIL"
        print(f"  [{flag}] {c['name']}: {c['measured']} (阈值 {c['threshold']})")
    inv = out["invariants"]
    print(f"对抗用例 {inv['n_passed']}/{inv['n_cases']}")
    for c in inv["cases"]:
        if not c["passed"]:
            print(f"  [FAIL] {c['name']}: {c['detail']}")
    st = inv.get("self_test", {})
    print(f"元用例 红 {st.get('n_went_red')}/{st.get('n_checked')} "
          f"对照绿 {st.get('n_stayed_green')}/{st.get('n_controls')} "
          f"coverage={st.get('coverage_frac')} uncovered={st.get('uncovered')}")
    exp = out["expectations"]
    print(f"期望 {exp['n']}：成立 {exp.get('n_holds')} "
          f"推翻 {exp['n_falsified']} 无法判定 {exp.get('n_inconclusive')}")
    for r in exp["rows"]:
        if r["verdict"] != "成立":
            print(f"  [{r['verdict']}] {r['id']} {r['title']}: {r['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
