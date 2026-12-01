# 多卡训练集合通信预检与梯度分桶规划

开跑前查出哪些阻塞集合调用会卡住；并在每卡缓冲上限内给出让反向传播 all_reduce
最早收尾的梯度切桶方案。

- `POST /precheck`：提交**各进程组成员**和**各 rank 按执行顺序排列的阻塞调用清单**，
  服务模拟配对执行并回报告：哪些调用能完成、哪些会卡住、为什么卡住。
- `POST /bucket-plan`：提交固定顺序的梯度、各 rank 就绪时刻与缓冲上限，返回最优切桶、
  各桶起止时刻与各卡峰值；没有满足上限的切法时明确报无解。

预检覆盖范围：**仅 SUM 语义的 `all_reduce` 与 `broadcast`**。

## 分桶规划模型（`POST /bucket-plan`）

把梯度按原序切成若干**连续**桶。对任一桶：

1. 发起条件 = 上一桶已完成 **且** 全组每个成员上该桶内所有梯度都已就绪；
2. 耗时 = 启动耗时 + 桶字节数 / 有效带宽，各 rank 同时发起、同时完成；
3. 每份梯度副本从本地就绪起占用等量缓冲，到所在桶完成时释放；
   **同一时刻先释放、再计入新就绪的副本**。

在每张卡的缓冲峰值都不超过其上限的切法中，选最后一桶完成时刻最早的；同分时取启动
（桶数）更少的，再按切点字典序。梯度数 ≤ 16，因此穷举 `2^(n-1) ≤ 32768` 种切法即得
全局最优（n=16、4 rank 的实测约 1 秒）。

无解时 `feasible=false`，`infeasible.message` 说明是哪张卡、差多少字节，并给出：

- `lower_bound_bytes`：该卡在“最早就绪时刻”必然同时在场的字节量，任何切法都降不下去；
- `min_possible_peak_bytes`：穷举全部切法后的最小可达峰值；
- `best_effort_plan`：超限最少的参考方案，便于调参（可能仍超限）。

### 请求

```json
{
  "group_id": "data_parallel",
  "ranks": [0, 1, 2, 3],
  "gradients": [
    {"grad_id": "fc1.weight", "num_bytes": 1000000,
     "ready_at_us": {"0": 0, "1": 0, "2": 0, "3": 0}},
    {"grad_id": "fc1.bias", "num_bytes": 1000000,
     "ready_at_us": {"0": 10, "1": 12, "2": 9, "3": 11}}
  ],
  "rank_buffers": [
    {"rank": 0, "buffer_bytes": 2500000},
    {"rank": 1, "buffer_bytes": 2500000},
    {"rank": 2, "buffer_bytes": 2500000},
    {"rank": 3, "buffer_bytes": 2500000}
  ],
  "launch_cost_us": 5,
  "bandwidth_bytes_per_us": 100000
}
```

- `ranks` 为 2～4 个；`gradients` 最多 16 个，其列表顺序就是切桶顺序。
- 每个梯度的 `ready_at_us` 必须恰好覆盖全部成员 rank，值 ≥ 0（从步首计，微秒）；
- `rank_buffers` 必须恰好覆盖全部成员 rank；`bandwidth_bytes_per_us` > 0。

### 响应

| 字段 | 含义 |
| --- | --- |
| `feasible` | 是否存在满足全部缓冲上限的切法 |
| `summary.partitions_evaluated` | 穷举的切法数（`2^(n-1)`） |
| `summary.feasible_partitions` / `optimal_partitions` | 可行切法数 / 达到最早完成的切法数 |
| `plan.final_end_us` | 最后一桶完成时刻 |
| `plan.buckets[]` | 每桶的 `grad_ids`、`num_bytes`、`ready_at_us`、`start_us`、`end_us`、`duration_us`、`idle_before_start_us` |
| `plan.rank_peaks[]` | 每卡 `peak_bytes`、`peak_at_us`、`headroom_bytes`、`holding_at_peak`、`utilization` |
| `infeasible` | 无解说明、各卡上下界、`best_effort_plan` |

### 样例

`/docs` 里 `POST /bucket-plan` 自带两个可选样例（可行 / 无解）；对应的可直接提交文件为
`examples/05_bucket_plan_feasible.json` 与 `examples/06_bucket_plan_infeasible.json`。

可行样例（4 rank、4 个 1MB 梯度、上限 2.5MB、启动 5us、带宽 100000 B/us）的实际结果：

```
桶0  fc1.weight          start=0.0   end=15.0   （1MB 传输 10us + 启动 5us）
桶1  fc1.bias            start=15.0  end=30.0   （全组 12us 就绪，等上一桶到 15us）
桶2  fc2.weight,fc2.bias start=30.0  end=55.0   （2MB 传输 20us + 启动 5us）
最后一桶完成 55.0us；各卡峰值 2.0MB，余量 0.5MB。
```

无解样例中 rank 0 在步首同时就绪 3×4MB = 12MB，超过 10MB 上限，任何切法都无法满足。

## 预检判定规则

- **同组按调用次序配对**：各成员对某组的第 k 次调用配成同一个会合（rendezvous）。
- **完成条件**：组成员全部到齐，且 `op` / `dtype` / `numel` 一致；`broadcast` 的
  `src` 也须一致。
- **阻塞语义**：每个 rank 完成当前调用才能推进到下一个。
- **组间互不影响**：某组卡住时，其余能完成的调用照常核完（按轮推进，直到没有进展）。
- **卡住分类**（互斥的三类问题 + 每个 stuck rank 的原因）：
  - `param_mismatch`：全员到齐但参数不符，回包给出不一致字段及每个 rank 的取值；
  - `missing_member_calls`：成员漏调——某成员提交的清单里根本没有这次调用；
  - `deadlock_cycles`：跨组互等——等待图上存在环，回包给出完整等待环
    （每个 rank 卡在哪个组、哪个位置、等谁）。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 服务起在 http://localhost:8000 ，交互文档在 http://localhost:8000/docs
```

`/docs` 里两个端点都带可选样例：`POST /precheck` 4 个（正常交错 / 参数不符 / 成员漏调 /
跨组互等），`POST /bucket-plan` 2 个（可行 / 无解），选中即可直接 Try it out。

## 可直接试的样例

服务启动后：

```bash
./examples/run_samples.sh            # 依次提交 examples/ 下全部样例（01-04 预检，05-06 分桶）
# 或单独提交：
curl -sX POST localhost:8000/precheck -H 'Content-Type: application/json' \
  --data @examples/04_cross_group_deadlock.json | python3 -m json.tool
curl -sX POST localhost:8000/bucket-plan -H 'Content-Type: application/json' \
  --data @examples/05_bucket_plan_feasible.json | python3 -m json.tool
```

## API

### `POST /precheck`

请求体：

```json
{
  "groups": [{"group_id": "G1", "ranks": [0, 1]}],
  "ranks": [
    {"rank": 0, "calls": [
      {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024}
    ]},
    {"rank": 1, "calls": [
      {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024}
    ]}
  ]
}
```

- `calls` 按该 rank 的执行顺序排列；`broadcast` 必填 `src`（须为组成员），
  `all_reduce` 不得填 `src`。
- 组成员可以不出现在 `ranks` 里，按空清单处理（其第一次组调用即构成漏调）。
- 引用未定义的组、非成员发起组调用、`src` 不在组内、组 ID 重复等返回 400。

响应要点：

| 字段 | 含义 |
| --- | --- |
| `ok` | 全部调用都能完成时为 `true` |
| `completed_calls[]` | 已完成的会合：组、组内第几次、参数、各成员及其调用位置、第几轮完成 |
| `issues.param_mismatch[]` | 参数不符：组、位置、不一致字段及每个 rank 的取值 |
| `issues.missing_member_calls[]` | 成员漏调：已到齐的 rank 及位置、漏调的 rank 及其对该组实际提交的次数 |
| `issues.deadlock_cycles[]` | 跨组互等：环上的 rank 及完整等待环（组、位置、等谁） |
| `stuck_ranks[]` | 每个被卡 rank 的当前调用与原因（`param_mismatch` / `deadlock_cycle` / `waiting_for_member` / `missing_member_call`） |

`positions` 等对象的 key 是 rank 的字符串形式（JSON 限制）。

## 本地开发与测试

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # 本地起服务
pytest tests/ -q                     # 41 个用例（预检 17 + 分桶 24）
```

## 目录结构

```
app/
  main.py           # FastAPI 入口与业务校验
  checker.py        # 预检：模拟执行 + 卡住分类 + 等待环检测
  bucket_planner.py # 分桶规划：穷举连续切法 + 单卡缓冲回放
  models.py         # 请求/响应模型与 /docs 样例
examples/           # 6 个可直接提交的样例 + run_samples.sh
tests/              # pytest 用例（含对分桶规划的独立暴力枚举交叉校验）
Dockerfile / docker-compose.yml
```

## 已知限制（待补）

### 预检

- 只覆盖 `all_reduce`(SUM) / `broadcast`；未建模 `all_gather` / `reduce_scatter` /
  `send`/`recv` 等原语。
- 假设每个 rank 的调用严格串行（单流）；未建模多 stream 并发或非阻塞调用。
- 参数一致性按 `dtype`/`numel`/`src` 精确匹配，不校验真实张量与设备。
- 每个等待强连通分量只输出一条代表环，不枚举所有基本环。
- 无鉴权/限流，仅供内网开跑前预检使用。

### 分桶规划

- 穷举 `2^(n-1)` 种连续切法，梯度数上限 16；超过时需要换成 DP / 剪枝。
- 通信时间按“启动 + 字节/带宽”的线性模型，未区分各 rank 的实际链路差异，
  未建模计算/通信重叠（bucket 与 bucket 之间严格串行）。
- 目标只优化“最后一桶完成时刻”，不优化平均完成时刻或总通信量；
  同分时才取更少启动次数。
- `best_effort_plan` 只是超限最少的参考，不保证是“最接近可行”的全局最优调参方向。
