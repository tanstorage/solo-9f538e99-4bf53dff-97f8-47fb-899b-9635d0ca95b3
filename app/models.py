"""请求/响应模型。

预检范围：仅 SUM 语义的 all_reduce 与 broadcast 两种阻塞集合调用。
分桶规划：给定固定顺序的梯度、各 rank 就绪时刻与缓冲上限，求最早完成顺延切法。
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------- 请求模型

class Call(BaseModel):
    """单个阻塞集合通信调用（在各 rank 的清单中按执行顺序排列）。"""

    group_id: str = Field(description="该调用所属的进程组")
    op: Literal["all_reduce", "broadcast"] = Field(
        description="集合原语；all_reduce 仅覆盖 SUM 语义"
    )
    dtype: str = Field(min_length=1, description="数据类型，如 float32 / float16 / int64")
    numel: int = Field(gt=0, description="元素个数")
    src: Optional[int] = Field(
        default=None,
        description="broadcast 的源 rank（须为组成员，且全组一致）；all_reduce 不得填写",
    )

    @model_validator(mode="after")
    def _check_src(self) -> "Call":
        if self.op == "broadcast" and self.src is None:
            raise ValueError("broadcast 必须填写 src")
        if self.op == "all_reduce" and self.src is not None:
            raise ValueError("all_reduce 不接受 src 字段")
        return self


class ProcessGroup(BaseModel):
    """一个进程组及其成员 rank。"""

    group_id: str = Field(description="进程组标识，请求内唯一")
    ranks: list[int] = Field(min_length=1, description="成员 rank 列表")

    @model_validator(mode="after")
    def _check_unique(self) -> "ProcessGroup":
        if len(set(self.ranks)) != len(self.ranks):
            raise ValueError("组成员 rank 重复")
        return self


class RankTrace(BaseModel):
    """单个 rank 按执行顺序排列的阻塞调用清单。"""

    rank: int
    calls: list[Call] = Field(default_factory=list, description="按执行顺序排列")


# ---- /docs 中可直接选用的请求样例 ----

NORMAL_INTERLEAVE = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
    ],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
    ],
}

PARAM_MISMATCH = {
    "groups": [{"group_id": "G1", "ranks": [0, 1]}],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 2048},
        ]},
    ],
}

MISSING_MEMBER = {
    "groups": [{"group_id": "G1", "ranks": [0, 1, 2]}],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": []},
    ],
}

CROSS_GROUP_DEADLOCK = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
        {"group_id": "G3", "ranks": [0, 2]},
        {"group_id": "G4", "ranks": [3, 4]},
    ],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
            {"group_id": "G3", "op": "broadcast", "dtype": "float32", "numel": 256, "src": 0},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": [
            {"group_id": "G3", "op": "broadcast", "dtype": "float32", "numel": 256, "src": 0},
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
        {"rank": 3, "calls": [
            {"group_id": "G4", "op": "all_reduce", "dtype": "float16", "numel": 128},
        ]},
        {"rank": 4, "calls": [
            {"group_id": "G4", "op": "all_reduce", "dtype": "float16", "numel": 128},
        ]},
    ],
}


class PrecheckRequest(BaseModel):
    """预检请求：各进程组成员 + 各 rank 按执行顺序排列的阻塞调用清单。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"summary": "正常交错：两组交错，全部完成", "value": NORMAL_INTERLEAVE},
                {"summary": "参数不符：numel 不一致", "value": PARAM_MISMATCH},
                {"summary": "成员漏调：rank 2 未调用 G1", "value": MISSING_MEMBER},
                {"summary": "跨组互等：0→1→2→0 等待环，G4 照常完成", "value": CROSS_GROUP_DEADLOCK},
            ]
        }
    )

    groups: list[ProcessGroup] = Field(min_length=1, description="进程组及成员")
    ranks: list[RankTrace] = Field(
        default_factory=list,
        description="各 rank 的阻塞调用清单；未提交的组成员按空清单处理",
    )


# ---------------------------------------------------------------- 响应模型

class CompletedCall(BaseModel):
    """一次成功会合的调用。"""

    round: int = Field(description="第几轮完成的（同一轮内互不依赖）")
    group_id: str
    group_call_index: int = Field(description="组内第几次调用（按各成员对该组的调用次序配对，从 0 计）")
    op: str
    dtype: str
    numel: int
    src: Optional[int]
    ranks: list[int]
    positions: dict[str, int] = Field(description="各成员该次调用在各自清单中的位置（key 为 rank 的字符串形式）")


class ParamMismatchIssue(BaseModel):
    """参数不符：全员到齐但 op/dtype/numel/src 不一致。"""

    group_id: str
    group_call_index: int
    ranks: list[int]
    positions: dict[str, int]
    mismatched_fields: dict[str, dict[str, Any]] = Field(
        description="不一致的字段 -> {rank: 该 rank 提交的取值}"
    )


class ArrivedRank(BaseModel):
    rank: int
    position: int


class MissingRank(BaseModel):
    rank: int
    submitted_calls_to_group: int = Field(description="该 rank 对此组实际提交的调用次数")


class MissingMemberIssue(BaseModel):
    """成员漏调：有成员到齐等待，但某成员提交的清单里根本没有这次调用。"""

    group_id: str
    group_call_index: int
    arrived: list[ArrivedRank]
    missing_ranks: list[MissingRank]


class CycleStep(BaseModel):
    """等待环上的一步：rank 卡在某次调用上，等待下一个 rank。"""

    rank: int
    group_id: str
    position: int = Field(description="该调用在此 rank 清单中的位置")
    group_call_index: int
    op: str
    waits_for: int


class DeadlockCycle(BaseModel):
    """跨组互等：完整的等待环。"""

    ranks_in_cycle: list[int]
    cycle: list[CycleStep]


class StuckRank(BaseModel):
    """一个被卡住的 rank 及其当前调用。"""

    rank: int
    position: int
    group_id: str
    group_call_index: int
    reason: Literal["param_mismatch", "deadlock_cycle", "waiting_for_member", "missing_member_call"]
    waits_for: list[int] = Field(description="正在等待的 rank（对方被卡在更早的调用上）")
    missing_calls: list[int] = Field(description="清单中根本没有本次调用的成员 rank")


class Issues(BaseModel):
    param_mismatch: list[ParamMismatchIssue]
    missing_member_calls: list[MissingMemberIssue]
    deadlock_cycles: list[DeadlockCycle]


class PrecheckResponse(BaseModel):
    ok: bool = Field(description="全部调用都能完成时为 true")
    summary: dict[str, int]
    completed_calls: list[CompletedCall]
    issues: Issues
    stuck_ranks: list[StuckRank]


# ---------------------------------------------------------------- 分桶规划

class GradientSpec(BaseModel):
    """一个梯度（全组合集顺序中的一项）。"""

    grad_id: str = Field(min_length=1, description="梯度标识，请求内唯一")
    num_bytes: int = Field(gt=0, description="该梯度每份副本的字节数")
    ready_at_us: dict[int, float] = Field(
        description="各 rank 从步首计的就绪时刻（微秒），key 为 rank；必须覆盖全部成员"
    )

    @model_validator(mode="after")
    def _check_ready(self) -> "GradientSpec":
        for r, t in self.ready_at_us.items():
            if t < 0:
                raise ValueError(f"grad_id={self.grad_id!r} 的 rank {r} 就绪时刻不能为负")
        return self


class RankBuffer(BaseModel):
    """单卡的缓冲上限。"""

    rank: int
    buffer_bytes: int = Field(ge=0, description="该 rank 同时可占用的缓冲上限（字节）")


# ---- /docs 中可直接选用的分桶规划样例 ----

BUCKET_PLAN_FEASIBLE = {
    "group_id": "data_parallel",
    "ranks": [0, 1, 2, 3],
    "gradients": [
        {"grad_id": "fc1.weight", "num_bytes": 1000000,
         "ready_at_us": {"0": 0, "1": 0, "2": 0, "3": 0}},
        {"grad_id": "fc1.bias", "num_bytes": 1000000,
         "ready_at_us": {"0": 10, "1": 12, "2": 9, "3": 11}},
        {"grad_id": "fc2.weight", "num_bytes": 1000000,
         "ready_at_us": {"0": 20, "1": 20, "2": 20, "3": 20}},
        {"grad_id": "fc2.bias", "num_bytes": 1000000,
         "ready_at_us": {"0": 30, "1": 30, "2": 30, "3": 30}},
    ],
    "rank_buffers": [
        {"rank": 0, "buffer_bytes": 2500000},
        {"rank": 1, "buffer_bytes": 2500000},
        {"rank": 2, "buffer_bytes": 2500000},
        {"rank": 3, "buffer_bytes": 2500000},
    ],
    "launch_cost_us": 5,
    "bandwidth_bytes_per_us": 100000,
}

BUCKET_PLAN_INFEASIBLE = {
    "group_id": "data_parallel",
    "ranks": [0, 1],
    "gradients": [
        {"grad_id": "emb.weight", "num_bytes": 4000000,
         "ready_at_us": {"0": 0, "1": 0}},
        {"grad_id": "attn.qkv", "num_bytes": 4000000,
         "ready_at_us": {"0": 0, "1": 1}},
        {"grad_id": "attn.out", "num_bytes": 4000000,
         "ready_at_us": {"0": 0, "1": 2}},
        {"grad_id": "mlp.fc1", "num_bytes": 4000000,
         "ready_at_us": {"0": 40, "1": 40}},
    ],
    "rank_buffers": [
        {"rank": 0, "buffer_bytes": 10000000},
        {"rank": 1, "buffer_bytes": 10000000},
    ],
    "launch_cost_us": 20,
    "bandwidth_bytes_per_us": 50000,
}


class BucketPlanRequest(BaseModel):
    """分桶规划请求：固定顺序的梯度 + 各 rank 就绪时刻/缓冲上限 + 通信参数。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"summary": "可行：4 rank / 4 梯度，容量 2.5MB，最优 3 桶", "value": BUCKET_PLAN_FEASIBLE},
                {"summary": "无解：rank 0 步首同时就绪 12MB，上限 10MB", "value": BUCKET_PLAN_INFEASIBLE},
            ]
        }
    )

    group_id: str = Field(min_length=1, description="进程组标识")
    ranks: list[int] = Field(
        min_length=2, max_length=4, description="组成员 rank（2～4 个）"
    )
    gradients: list[GradientSpec] = Field(
        min_length=1,
        max_length=16,
        description="梯度序列（按原序切桶，顺序即列表顺序）",
    )
    rank_buffers: list[RankBuffer] = Field(
        min_length=2, max_length=4, description="各 rank 的缓冲上限"
    )
    launch_cost_us: float = Field(
        ge=0, description="单次 all_reduce 的通信启动耗时（微秒）"
    )
    bandwidth_bytes_per_us: float = Field(
        gt=0, description="有效带宽（字节/微秒）"
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> "BucketPlanRequest":
        if len(set(self.ranks)) != len(self.ranks):
            raise ValueError("ranks 重复")
        rank_set = set(self.ranks)
        ids = [g.grad_id for g in self.gradients]
        if len(set(ids)) != len(ids):
            raise ValueError("grad_id 重复")
        for g in self.gradients:
            keys = set(g.ready_at_us)
            if keys != rank_set:
                missing = sorted(rank_set - keys)
                extra = sorted(keys - rank_set)
                raise ValueError(
                    f"梯度 {g.grad_id!r} 的 ready_at_us 必须覆盖全部成员 rank；"
                    f"缺少 {missing}，多出 {extra}"
                )
        buf_ranks = [b.rank for b in self.rank_buffers]
        if len(set(buf_ranks)) != len(buf_ranks):
            raise ValueError("rank_buffers 中 rank 重复")
        if set(buf_ranks) != rank_set:
            raise ValueError("rank_buffers 必须覆盖且仅覆盖全部成员 rank")
        return self


# ---------------------------------------------------------------- 分桶规划响应

class BucketInfo(BaseModel):
    """一个桶：覆盖的连续梯度、起止时刻与耗时。"""

    index: int
    first_gradient_index: int
    last_gradient_index: int
    grad_ids: list[str]
    num_bytes: int
    ready_at_us: float = Field(description="桶内全部梯度在全组各 rank 上都就绪的时刻")
    start_us: float = Field(description="发起 all_reduce 的时刻")
    end_us: float = Field(description="该桶 all_reduce 完成（缓冲释放）的时刻")
    duration_us: float = Field(description="启动耗时 + 桶字节数 / 带宽")
    idle_before_start_us: float = Field(description="全组就绪后到真正发起的空等")


class RankPeak(BaseModel):
    rank: int
    buffer_bytes: int
    peak_bytes: int
    peak_at_us: float
    headroom_bytes: int
    holding_at_peak: list[str] = Field(description="峰值时刻仍在占用缓冲的梯度")
    utilization: Optional[float] = Field(description="峰值 / 上限")


class BucketPlan(BaseModel):
    final_end_us: float = Field(description="最后一桶完成时刻")
    bucket_count: int
    bucket_launch_count: int = Field(description="通信启动次数")
    buckets: list[BucketInfo]
    rank_peaks: list[RankPeak]


class RankBound(BaseModel):
    rank: int
    buffer_bytes: int
    lower_bound_bytes: int = Field(description="任何切法都无法避免的同时在场字节数下界")
    min_possible_peak_bytes: int = Field(description="穷举全部切法得到的最小可达峰值")


class InfeasibleInfo(BaseModel):
    message: str
    rank_bounds: list[RankBound]
    best_effort_plan: Optional[BucketPlan] = Field(
        description="超限最少的切法，仅供调参参考；可行时为 null"
    )


class PlanSummary(BaseModel):
    gradient_count: int
    rank_count: int
    partitions_evaluated: int
    feasible_partitions: int
    optimal_partitions: int = Field(description="达到最早完成时刻的切法数")
    bucket_count: Optional[int]
    final_end_us: Optional[float]


class BucketPlanResponse(BaseModel):
    feasible: bool
    group_id: str
    ranks: list[int]
    summary: PlanSummary
    plan: Optional[BucketPlan]
    infeasible: Optional[InfeasibleInfo]
