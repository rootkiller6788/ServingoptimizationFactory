# diagnostics/

**这里不是测试。** 测试（门槛 + 对抗用例）随 `main.py run` 一起跑，
在 `out/acceptance.json` 与 `out/invariants.json` 里。

这里是**诊断脚本**：README 附录 C 里每一条实测读数，都能在下面找到
产出它的脚本。它们的共同点是**跑得比 `run` 慢、但只回答一个问题** ——
所以不进流水线，只在需要复现某个结论时手动跑。

```bash
python diagnostics/lever8.py     # 例：复现那张权威的 chunk 档位表
```

全部脚本**零第三方依赖**，直接 `python diagnostics/<name>.py` 即可
（脚本自己把 `src/` 放进 `sys.path`，从哪跑都一样）。

## 索引

### 杠杆测量（「这个旋钮到底有没有用」）

| 脚本 | 回答的问题 |
| --- | --- |
| `lever.py` | `batch_size` 的响应曲线 —— 实测 8/16/32/64 **逐位相同**（KV 池才是瓶颈） |
| `lever2.py` | `prefill_chunk` 是不是剩下的唯一可用杠杆 |
| `lever3.py` | 细扫 `prefill_chunk`，定位最优区间（发现网格漏掉了好区域） |
| `lever4.py` | 不同**负载水平**下 `prefill_chunk` 的最优档位 |
| `lever5.py` | 对**产物里实际的三个基准**扫 `prefill_chunk`（最优与其它维度耦合） |
| `lever6.py` | **单条流**、四个场景的 chunk 档位表。⚠️ 网格里没有 80，所以它把 64 报成最优 —— 反面教材 |
| `lever7.py` | chunk 曲线在 96 附近是**光滑的**还是**尖刺的**（判断是不是步长混叠） |
| `lever8.py` | **权威表**：跨 8 条请求流、单一口径的 chunk 档位表。`adaptive.py` / `schema.py` 引用的是它 |

### 闭环控制器

| 脚本 | 回答的问题 |
| --- | --- |
| `ctl.py` | 控制器为什么在 `burst_3x` 上采纳更差的档位（块间负载不对称 vs 分位数口径） |
| `ctlpar.py` | 闭环参数的可行域在哪（10 组 `(window_steps, probe_period, min_queue_depth)` 扫描） |
| `ctlrun.py` | 闭环的**跑道**够不够（扫窗口/块长度），以及切换**方向**对不对 |
| `adapt.py` | 只看闭环对照那一段的读数（调试时把范围压到最小） |

### 期望与空间

| 脚本 | 回答的问题 |
| --- | --- |
| `e5.py` | E5「搜索优于随机」为什么被推翻 —— 沿**预算**扫描，看是「小预算假象」还是「结构性」 |
| `cap.py` | 系统的**容量**与容量随策略的散布（与到达率无关的能力读数） |
| `front.py` | 在候选工作点上，3 目标前沿到底有多少信号 |
| `sweep.py` | 找工作点（可行点够不够、每轴有没有非零散布） |
| `vrampick.py` | VRAM 上限该定在哪，才能让「显存」这条约束**也是 binding** 的 |
| `scan.py` | 负载-吞吐的拐点在哪 |
| `diag.py` | 把模拟时间分解到 prefill / decode / idle |

### 骨架与流程

| 脚本 | 回答的问题 |
| --- | --- |
| `bootstrap_config.py` | 把 `config.DEFAULTS` 落成 `configs/default.json`（改完 DEFAULTS 必须跑它，否则 `run` 会被一致性保险丝拦下） |
| `smoke.py` | 基础层能不能跑通（模型/硬件/请求流/模拟/指标一条链） |
| `probe.py` | 手选策略 + 小规模搜索，确认**可行点存在** |
| `runred.py` | 用**缩减预算**跑整条流水线（快速暴露错误，不等 1 分钟） |

### 文档核对

| 脚本 | 回答的问题 |
| --- | --- |
| `check_readme.py` | README 附录 B 的**每个数字**能不能从最终 `out/` 重新导出；A.3 的「写盘」列与 `--help` 是否一致；附录 C 编号是否连续且接得上上一项目 |

⚠️ `check_readme.py` **不是**「跑一遍看看」的脚本，它是**判据**：
它不过，README 就是错的。所以改完 README 的附录 B 一定要跑它
（第十二节的验收清单里列了它）。

## 一条约定

`out/` 里**名字以下划线开头**的文件是临时文件，`run` 启动时会清掉
（见 `emit.prune_out_dir`）。诊断脚本如果需要落盘中转，请写到别处 ——
不要把临时文件混进产物目录。
