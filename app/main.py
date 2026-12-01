"""FastAPI 入口：POST /precheck 做开跑前预检，/docs 里可直接试跑样例。

POST /bucket-plan 在同一服务里提供梯度分桶规划。
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .bucket_planner import run_bucket_plan
from .checker import run_precheck
from .models import BucketPlanRequest, BucketPlanResponse, PrecheckRequest, PrecheckResponse

app = FastAPI(
    title="多卡训练集合通信预检 / 分桶规划",
    description=(
        "开跑前提交各进程组成员、各 rank 按执行顺序排列的阻塞调用清单，"
        "模拟同组按调用次序配对（成员到齐且 op/dtype/numel 一致、broadcast 的 src 一致才完成，"
        "每个 rank 完成当前调用才能继续），找出会卡住的调用："
        "参数不符、成员漏调、跨组互等（给出完整等待环）。"
        "仅覆盖 SUM 的 all_reduce 与 broadcast。"
        "另提供 POST /bucket-plan：在每卡缓冲上限内求让最后一桶最早完成的梯度切桶方案。"
    ),
    version="1.1.0",
)


@app.get("/healthz", summary="健康检查")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/precheck", response_model=PrecheckResponse, summary="预检阻塞调用")
def precheck(req: PrecheckRequest) -> dict:
    _validate(req)
    return run_precheck(req)


@app.post(
    "/bucket-plan",
    response_model=BucketPlanResponse,
    summary="梯度分桶规划（缓冲上限内最早完成）",
)
def bucket_plan(req: BucketPlanRequest) -> dict:
    return run_bucket_plan(req)


def _validate(req: PrecheckRequest) -> None:
    """业务规则校验（模式校验之外的部分）。"""
    ids = [g.group_id for g in req.groups]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise HTTPException(400, f"group_id 重复: {dup}")
    members = {g.group_id: set(g.ranks) for g in req.groups}
    seen: set[int] = set()
    for rt in req.ranks:
        if rt.rank in seen:
            raise HTTPException(400, f"rank {rt.rank} 的调用清单重复提交")
        seen.add(rt.rank)
        for i, c in enumerate(rt.calls):
            if c.group_id not in members:
                raise HTTPException(
                    400, f"rank {rt.rank} 第 {i} 个调用引用了未定义的组 '{c.group_id}'"
                )
            if rt.rank not in members[c.group_id]:
                raise HTTPException(
                    400, f"rank {rt.rank} 不是组 '{c.group_id}' 的成员，不能发起该组调用"
                )
            if c.op == "broadcast" and c.src not in members[c.group_id]:
                raise HTTPException(
                    400,
                    f"rank {rt.rank} 第 {i} 个调用的 src={c.src} 不在组 '{c.group_id}' 内",
                )
