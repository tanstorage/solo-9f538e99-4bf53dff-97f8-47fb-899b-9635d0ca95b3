"""梯度分桶规划核心逻辑。

模型（与需求逐条对应）：
- 输入是固定顺序的梯度序列；切法只能把该序列切成若干**连续**的桶。
- 每个梯度在每个组成员 rank 上各有一份副本，字节数相同，本地就绪时刻可不同。
- 桶的 all_reduce 只有在“上一桶完成”且“全组所有成员上该桶内全部梯度都就绪”后才发起。
- 单桶耗时 = 启动耗时 + 桶字节数 / 有效带宽；各 rank 视为同时发起、同时完成。
- 每份梯度副本从该 rank 本地就绪时占用等量缓冲，直到所在桶完成才释放；
  同一时刻先释放、再计入新就绪的副本。
- 目标：在所有 rank 峰值都不超过缓冲上限的切法中，让最后一桶的完成时刻最早。
  同分时取启动次数更少（桶更少）的方案，再按切点字典序。

穷举 2^(n-1) 种切法（n <= 16，最多 32768 种），逐个模拟即可。
"""
from __future__ import annotations

from math import inf

from .models import BucketPlanRequest


# 时间量化精度：消除浮点累加顺序带来的“伪先后”，1e-9 us 远小于任何有意义的时间。
_PRECISION = 9


def _q(x: float) -> float:
    return round(x, _PRECISION)


def run_bucket_plan(req: BucketPlanRequest) -> dict:
    ranks = sorted(req.ranks)
    n = len(req.gradients)
    grad_ids = [g.grad_id for g in req.gradients]
    sizes = [g.num_bytes for g in req.gradients]
    ready = [{r: g.ready_at_us[r] for r in ranks} for g in req.gradients]
    caps = {rb.rank: rb.buffer_bytes for rb in req.rank_buffers}
    launch = req.launch_cost_us
    bandwidth = req.bandwidth_bytes_per_us

    # 前缀和 + 任意连续区间的就绪时刻：桶的发起前置条件只依赖这两项。
    prefix = [0] * (n + 1)
    for i, s in enumerate(sizes):
        prefix[i + 1] = prefix[i] + s

    interval_ready: list[list[float]] = [[0.0] * (n + 1) for _ in range(n)]
    for a in range(n):
        row = interval_ready[a]
        for b in range(a + 1, n + 1):
            row[b] = max(ready[i][r] for i in range(a, b) for r in ranks)

    # 每个 rank 在“最早就绪时刻”必然同时在场的字节数：任何切法都无法降低的下界
    # （任一桶的完成时刻都严格晚于其内梯度的就绪时刻，该时刻不会有任何释放）。
    lower_bounds: dict[int, int] = {}
    for r in ranks:
        t0 = min(ready[i][r] for i in range(n))
        lower_bounds[r] = sum(sizes[i] for i in range(n) if ready[i][r] == t0)

    min_possible_peak: dict[int, int] = {r: inf for r in ranks}

    # 每 rank 预排序：按就绪时刻升序（同刻按梯度下标），并给出各不同时刻的累计字节。
    # 任意时刻 t 的占用 = (就绪 <= t 的累计字节) - (桶完成 <= t 的累计字节)，
    # 因为完成时刻总晚于自身就绪，后者一定是前者的子集；同刻先释放即“<= t”口径。
    ready_groups: dict[int, list[tuple[float, int]]] = {}
    for r in ranks:
        order = sorted(range(n), key=lambda i: (ready[i][r], i))
        groups: list[tuple[float, int]] = []
        cum = 0
        k = 0
        while k < n:
            t = _q(ready[order[k]][r])
            while k < n and _q(ready[order[k]][r]) == t:
                cum += sizes[order[k]]
                k += 1
            groups.append((t, cum))
        ready_groups[r] = groups

    partitions = 1 << (n - 1) if n > 1 else 1
    feasible_partitions = 0
    best_feasible_key: tuple | None = None
    best_feasible: tuple[list[dict], dict[int, float], float] | None = None
    feasible_ends: list[float] = []
    best_effort_key: tuple | None = None
    best_effort: tuple[list[dict], dict[int, float], float] | None = None

    for mask in range(partitions):
        # 切点 i 表示第 i-1 与第 i 个梯度之间断开（i = 1..n-1）。
        cuts = [0]
        for i in range(1, n):
            if mask & (1 << (i - 1)):
                cuts.append(i)
        cuts.append(n)

        buckets = _build_buckets(cuts, sizes, prefix, interval_ready, launch, bandwidth)
        ends = [b["end_us"] for b in buckets]
        bucket_sizes = [b["num_bytes"] for b in buckets]
        peak_bytes = {
            r: _fast_peak(ready_groups[r], ends, bucket_sizes) for r in ranks
        }
        for r in ranks:
            if peak_bytes[r] < min_possible_peak[r]:
                min_possible_peak[r] = peak_bytes[r]

        final_end = _q(buckets[-1]["end_us"])
        key = (final_end, len(buckets), tuple(cuts))

        if all(peak_bytes[r] <= caps[r] for r in ranks):
            feasible_partitions += 1
            feasible_ends.append(final_end)
            if best_feasible_key is None or key < best_feasible_key:
                best_feasible_key = key
                best_feasible = (buckets, peak_bytes, final_end)
        else:
            # 无解时的“最接近”方案：先让超限最严重的卡超得最少，再少启动。
            overflow = max(peak_bytes[r] - caps[r] for r in ranks)
            effort_key = (overflow, len(buckets), tuple(cuts))
            if best_effort_key is None or effort_key < best_effort_key:
                best_effort_key = effort_key
                best_effort = (buckets, peak_bytes, final_end)

    best_plan = (
        _plan_dict(best_feasible, grad_ids, caps, ready, sizes, n) if best_feasible else None
    )
    summary = {
        "gradient_count": n,
        "rank_count": len(ranks),
        "partitions_evaluated": partitions,
        "feasible_partitions": feasible_partitions,
        "optimal_partitions": feasible_ends.count(min(feasible_ends)) if feasible_ends else 0,
        "bucket_count": best_plan["bucket_count"] if best_plan else None,
        "final_end_us": best_plan["final_end_us"] if best_plan else None,
    }

    if best_plan is not None:
        return {
            "feasible": True,
            "group_id": req.group_id,
            "ranks": ranks,
            "summary": summary,
            "plan": best_plan,
            "infeasible": None,
        }

    return {
        "feasible": False,
        "group_id": req.group_id,
        "ranks": ranks,
        "summary": summary,
        "plan": None,
        "infeasible": {
            "message": _infeasible_message(ranks, caps, lower_bounds, min_possible_peak),
            "rank_bounds": [
                {
                    "rank": r,
                    "buffer_bytes": caps[r],
                    "lower_bound_bytes": lower_bounds[r],
                    "min_possible_peak_bytes": int(min_possible_peak[r]),
                }
                for r in ranks
            ],
            "best_effort_plan": (
                _plan_dict(best_effort, grad_ids, caps, ready, sizes, n) if best_effort else None
            ),
        },
    }


def _build_buckets(
    cuts: list[int],
    sizes: list[int],
    prefix: list[int],
    interval_ready: list[list[float]],
    launch: float,
    bandwidth: float,
) -> list[dict]:
    buckets: list[dict] = []
    prev_end = 0.0
    for k in range(len(cuts) - 1):
        a, b = cuts[k], cuts[k + 1]
        total = prefix[b] - prefix[a]
        ready_at = interval_ready[a][b]
        start = ready_at if k == 0 else max(ready_at, prev_end)
        duration = launch + total / bandwidth
        end = start + duration
        buckets.append({
            "index": k,
            "first_gradient_index": a,
            "last_gradient_index": b - 1,
            "num_bytes": total,
            "ready_at_us": _q(ready_at),
            "start_us": _q(start),
            "end_us": _q(end),
            "duration_us": _q(duration),
            "idle_before_start_us": _q(start - ready_at),
        })
        prev_end = end
    return buckets


def _fast_peak(
    groups: list[tuple[float, int]],
    ends: list[float],
    bucket_sizes: list[int],
) -> int:
    """把“就绪累计”和“释放累计”两个单调序列归并，取最大占用。

    groups: 各不同就绪时刻及其“<= t 的累计就绪字节”（升序）。
    ends: 各桶完成时刻（升序，桶在时间上串行）。
    """
    released = 0
    peak = 0
    j, m = 0, len(ends)
    for t, cum_ready in groups:
        while j < m and ends[j] <= t:
            released += bucket_sizes[j]
            j += 1
        held = cum_ready - released
        if held > peak:
            peak = held
    return peak


def _rank_peak_in_buckets(
    rank: int,
    sizes: list[int],
    ready: list[dict[int, float]],
    buckets: list[dict],
    n: int,
) -> dict:
    """单 rank 的缓冲占用回放：同刻先释放（kind=0），再计入新就绪（kind=1）。

    只对最终选定方案调用一次，用于给出峰值时刻与峰值时仍在占用的梯度。
    """
    bucket_end = [0.0] * n
    for b in buckets:
        for i in range(b["first_gradient_index"], b["last_gradient_index"] + 1):
            bucket_end[i] = b["end_us"]

    events: list[tuple[float, int, int]] = []
    for i in range(n):
        events.append((_q(ready[i][rank]), 1, i))
        events.append((_q(bucket_end[i]), 0, i))
    events.sort()

    held = 0
    peak = 0
    peak_at = 0.0
    active: set[int] = set()
    peak_active: list[int] = []
    idx, m = 0, len(events)
    while idx < m:
        t = events[idx][0]
        while idx < m and events[idx][0] == t and events[idx][1] == 0:
            i = events[idx][2]
            held -= sizes[i]
            active.discard(i)
            idx += 1
        while idx < m and events[idx][0] == t and events[idx][1] == 1:
            i = events[idx][2]
            held += sizes[i]
            active.add(i)
            idx += 1
        if held > peak:
            peak = held
            peak_at = t
            peak_active = sorted(active)

    return {
        "peak_bytes": peak,
        "peak_at_us": _q(peak_at),
        "peak_gradients": peak_active,
    }


def _plan_dict(
    chosen: tuple[list[dict], dict[int, float], float],
    grad_ids: list[str],
    caps: dict[int, int],
    ready: list[dict[int, float]],
    sizes: list[int],
    n: int,
) -> dict:
    buckets, peak_bytes, final_end = chosen
    for bucket in buckets:
        bucket["grad_ids"] = [
            grad_ids[i]
            for i in range(bucket["first_gradient_index"], bucket["last_gradient_index"] + 1)
        ]
    bucketed = [
        {**b} for b in buckets
    ]
    rank_peaks = []
    for r in sorted(peak_bytes):
        detail = _rank_peak_in_buckets(r, sizes, ready, bucketed, n)
        cap = caps[r]
        rank_peaks.append({
            "rank": r,
            "buffer_bytes": cap,
            "peak_bytes": detail["peak_bytes"],
            "peak_at_us": detail["peak_at_us"],
            "headroom_bytes": cap - detail["peak_bytes"],
            "holding_at_peak": [grad_ids[i] for i in detail["peak_gradients"]],
            "utilization": detail["peak_bytes"] / cap if cap > 0 else None,
        })
    return {
        "final_end_us": _q(final_end),
        "bucket_count": len(buckets),
        "bucket_launch_count": len(buckets),
        "buckets": bucketed,
        "rank_peaks": rank_peaks,
    }


def _infeasible_message(
    ranks: list[int],
    caps: dict[int, int],
    lower_bounds: dict[int, int],
    min_possible_peak: dict[int, int],
) -> str:
    parts = []
    for r in ranks:
        if lower_bounds[r] > caps[r]:
            parts.append(
                f"rank {r} 在最早就绪时刻就需同时缓冲 {lower_bounds[r]} 字节，"
                f"超过上限 {caps[r]} 字节，任何切法都无法满足"
            )
    if not parts:
        for r in ranks:
            if min_possible_peak[r] > caps[r]:
                parts.append(
                    f"穷举全部切法后 rank {r} 的最小可达峰值仍为 "
                    f"{int(min_possible_peak[r])} 字节，超过上限 {caps[r]} 字节"
                )
    if not parts:  # 穷举下不应出现；保底文案。
        parts.append("不存在满足各 rank 缓冲上限的切法")
    return "无可行切法：" + "；".join(parts)
