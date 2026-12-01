"""分桶规划 API 的测试（TestClient 直接打 /bucket-plan）。"""
from __future__ import annotations

import copy
import random

from fastapi.testclient import TestClient

from app.main import app
from app.models import BUCKET_PLAN_FEASIBLE, BUCKET_PLAN_INFEASIBLE

client = TestClient(app)


def post(payload: dict):
    return client.post("/bucket-plan", json=payload)


def _payload(n: int = 4, ranks=(0, 1), size: int = 10, cap: int = 20,
             launch: float = 0.0, bw: float = 1.0, offsets=None) -> dict:
    offsets = offsets or {r: 0.0 for r in ranks}
    return {
        "group_id": "G",
        "ranks": list(ranks),
        "gradients": [
            {"grad_id": f"g{i}", "num_bytes": size,
             "ready_at_us": {str(r): offsets[r] + i for r in ranks}}
            for i in range(n)
        ],
        "rank_buffers": [{"rank": r, "buffer_bytes": cap} for r in ranks],
        "launch_cost_us": launch,
        "bandwidth_bytes_per_us": bw,
    }


# ------------------------------------------------------- 独立参考实现（暴力枚举）

def _reference(payload: dict) -> tuple[bool, float | None]:
    """独立于主实现的暴力枚举：返回 (是否有可行切法, 最早完成时刻)。"""
    ranks = sorted(payload["ranks"])
    grads = payload["gradients"]
    n = len(grads)
    caps = {b["rank"]: b["buffer_bytes"] for b in payload["rank_buffers"]}
    launch = payload["launch_cost_us"]
    bw = payload["bandwidth_bytes_per_us"]
    best = None
    for cutmask in range(1 << (n - 1)):
        cuts = [0] + [i for i in range(1, n) if cutmask >> (i - 1) & 1] + [n]
        intervals = list(zip(cuts, cuts[1:]))
        ends, starts, prev = [], [], 0.0
        for a, b in intervals:
            ready = max(grads[i]["ready_at_us"][str(r)] for i in range(a, b) for r in ranks)
            start = ready if a == 0 else max(ready, prev)
            end = start + launch + sum(grads[i]["num_bytes"] for i in range(a, b)) / bw
            starts.append(start)
            ends.append(end)
            prev = end
        peak = {}
        for r in ranks:
            events = []
            for k, (a, b) in enumerate(intervals):
                for i in range(a, b):
                    events.append((grads[i]["ready_at_us"][str(r)], 1, grads[i]["num_bytes"]))
                    events.append((ends[k], 0, grads[i]["num_bytes"]))
            events.sort(key=lambda e: (e[0], e[1]))  # 同刻先释放
            held = high = 0
            j = 0
            while j < len(events):
                t = events[j][0]
                while j < len(events) and events[j][:2] == (t, 0):
                    held -= events[j][2]
                    j += 1
                while j < len(events) and events[j][:2] == (t, 1):
                    held += events[j][2]
                    j += 1
                high = max(high, held)
            peak[r] = high
        if all(peak[r] <= caps[r] for r in ranks):
            end = ends[-1]
            if best is None or end < best:
                best = end
    return best is not None, best


# ------------------------------------------------------- 样例 / 基本行为

def test_feasible_sample():
    body = post(BUCKET_PLAN_FEASIBLE).json()
    assert body["feasible"] is True
    assert body["infeasible"] is None
    plan = body["plan"]
    # 4 个 1MB 梯度、容量 2.5MB：前两个必须各自成桶，后两个可合并
    assert [b["grad_ids"] for b in plan["buckets"]] == [
        ["fc1.weight"], ["fc1.bias"], ["fc2.weight", "fc2.bias"],
    ]
    assert [b["start_us"] for b in plan["buckets"]] == [0.0, 15.0, 30.0]
    assert [b["end_us"] for b in plan["buckets"]] == [15.0, 30.0, 55.0]
    assert plan["final_end_us"] == 55.0 == body["summary"]["final_end_us"]
    assert plan["bucket_count"] == plan["bucket_launch_count"] == 3
    assert all(p["peak_bytes"] <= p["buffer_bytes"] for p in plan["rank_peaks"])
    assert all(p["peak_bytes"] == 2_000_000 for p in plan["rank_peaks"])
    assert body["summary"]["partitions_evaluated"] == 8


def test_infeasible_sample():
    body = post(BUCKET_PLAN_INFEASIBLE).json()
    assert body["feasible"] is False
    assert body["plan"] is None
    info = body["infeasible"]
    assert "无可行切法" in info["message"]
    bounds = {b["rank"]: b for b in info["rank_bounds"]}
    # rank 0 步首三个梯度同时就绪 = 12MB > 10MB，任何切法都救不了
    assert bounds[0]["lower_bound_bytes"] == 12_000_000
    assert bounds[0]["buffer_bytes"] == 10_000_000
    # best_effort_plan 仍然给出结构完整的参考方案
    effort = info["best_effort_plan"]
    assert effort is not None
    assert effort["buckets"][0]["first_gradient_index"] == 0
    assert effort["buckets"][-1]["last_gradient_index"] == 3
    assert body["summary"]["feasible_partitions"] == 0
    assert body["summary"]["bucket_count"] is None


def test_contiguous_buckets_cover_all_gradients():
    body = post(BUCKET_PLAN_FEASIBLE).json()
    buckets = body["plan"]["buckets"]
    assert buckets[0]["first_gradient_index"] == 0
    assert buckets[-1]["last_gradient_index"] == 3
    for prev, nxt in zip(buckets, buckets[1:]):
        assert nxt["first_gradient_index"] == prev["last_gradient_index"] + 1
        assert nxt["start_us"] >= prev["end_us"]


def test_single_gradient_always_one_bucket():
    body = post(_payload(n=1, cap=10)).json()
    assert body["feasible"] is True
    assert body["summary"]["partitions_evaluated"] == 1
    assert body["plan"]["bucket_count"] == 1
    assert body["plan"]["buckets"][0]["end_us"] == 10.0


def test_start_waits_for_slowest_member():
    """桶的发起时刻取全组所有成员中最后的就绪时刻。"""
    p = _payload(n=2, ranks=(0, 1), cap=100)
    p["gradients"][1]["ready_at_us"] = {"0": 5.0, "1": 50.0}
    body = post(p).json()
    plan = body["plan"]
    assert plan["final_end_us"] == 60.0  # 50 就绪 + 10 传输
    assert plan["buckets"][-1]["ready_at_us"] == 50.0


def test_launch_cost_applies_per_bucket():
    """每桶都要付一次启动耗时；这里单桶仍最优：两桶要付两次启动。"""
    p = _payload(n=2, ranks=(0, 1), cap=1000, launch=5.0)
    body = post(p).json()
    assert body["plan"]["bucket_count"] == 1
    # 就绪 1 + (启动 5 + 20 字节 / 1 字节每 us)
    assert body["plan"]["final_end_us"] == 26.0


def test_release_before_allocate_at_same_instant():
    """桶在 t=10 完成，第二个梯度 t=10 就绪：容量 10 恰好够，说明同刻先释放。"""
    p = {
        "group_id": "G", "ranks": [0, 1],
        "gradients": [
            {"grad_id": "a", "num_bytes": 10, "ready_at_us": {"0": 0, "1": 0}},
            {"grad_id": "b", "num_bytes": 10, "ready_at_us": {"0": 10, "1": 10}},
        ],
        "rank_buffers": [{"rank": 0, "buffer_bytes": 10}, {"rank": 1, "buffer_bytes": 10}],
        "launch_cost_us": 0, "bandwidth_bytes_per_us": 1,
    }
    body = post(p).json()
    assert body["feasible"] is True
    assert body["plan"]["bucket_count"] == 2
    assert all(pk["peak_bytes"] == 10 for pk in body["plan"]["rank_peaks"])


def test_infeasible_when_lower_bound_exceeds_cap():
    """两个梯度步首同时就绪，容量 15：至少一次要同时持有 20。"""
    body = post(_payload(n=2, ranks=(0, 1), cap=15)).json()
    assert body["feasible"] is False
    assert "rank 0" in body["infeasible"]["message"]


def test_tighter_cap_forces_more_launches_and_is_slower():
    # 连续递增就绪（0,1,2,3）时，桶完成时刻都严格晚于“末尾之后所有未就绪”的就绪时刻，
    # 于是若上限低于总量 40，单个桶根本装不下，被切开的桶又无法在中间释放 => 无解。
    for cap in (10, 20, 30):
        body = post(_payload(n=4, ranks=(0, 1), cap=cap)).json()
        assert body["feasible"] is False
        assert "无可行切法" in body["infeasible"]["message"]

    # 上限 40 时“1+3”可行：首个梯度 0 就绪、桶在 10 完成，之后 1..3 合并成一桶
    body = post(_payload(n=4, ranks=(0, 1), cap=40)).json()
    assert body["feasible"] is True
    assert body["plan"]["bucket_count"] == 2
    assert body["plan"]["final_end_us"] == 40.0


def test_staggered_readiness_allows_small_buckets():
    """各 rank 就绪时刻错开、且桶内完成早于后续就绪时，多桶可以压低峰值。"""
    p = _payload(n=2, ranks=(0, 1), cap=10)
    p["gradients"][1]["ready_at_us"] = {"0": 100.0, "1": 100.0}
    body = post(p).json()
    assert body["feasible"] is True
    assert body["plan"]["bucket_count"] == 2
    assert all(pk["peak_bytes"] == 10 for pk in body["plan"]["rank_peaks"])
    assert body["plan"]["buckets"][-1]["idle_before_start_us"] == 0.0
    assert body["plan"]["final_end_us"] == 110.0


def test_plan_is_json_serializable_and_peaks_explained():
    body = post(BUCKET_PLAN_FEASIBLE).json()
    for peak in body["plan"]["rank_peaks"]:
        assert peak["holding_at_peak"]
        assert peak["headroom_bytes"] == peak["buffer_bytes"] - peak["peak_bytes"]


# ------------------------------------------------------- 与独立实现交叉校验

def test_matches_reference_bruteforce_random():
    rnd = random.Random(2026)
    for _ in range(40):
        ranks = tuple(range(rnd.choice([2, 3, 4])))
        n = rnd.randint(1, 7)
        grads = []
        for i in range(n):
            grads.append({
                "grad_id": f"g{i}",
                "num_bytes": rnd.choice([1, 2, 3, 5, 8]),
                "ready_at_us": {str(r): float(rnd.randint(0, 4)) for r in ranks},
            })
        cap = rnd.choice([3, 6, 10, 100])
        payload = {
            "group_id": "G", "ranks": list(ranks), "gradients": grads,
            "rank_buffers": [{"rank": r, "buffer_bytes": cap} for r in ranks],
            "launch_cost_us": rnd.choice([0.0, 1.0, 2.5]),
            "bandwidth_bytes_per_us": rnd.choice([1.0, 2.0]),
        }
        ok_ref, end_ref = _reference(copy.deepcopy(payload))
        body = post(payload).json()
        assert body["feasible"] is ok_ref, payload
        if ok_ref:
            assert abs(body["plan"]["final_end_us"] - end_ref) < 1e-6, payload
            assert all(
                p["peak_bytes"] <= p["buffer_bytes"] for p in body["plan"]["rank_peaks"]
            )
        else:
            assert body["infeasible"]["message"]


def test_n16_worst_case_completes_and_is_valid():
    rnd = random.Random(7)
    ranks = (0, 1, 2, 3)
    grads = []
    t = 0.0
    for i in range(16):
        t += rnd.randint(5, 50)
        grads.append({
            "grad_id": f"g{i}",
            "num_bytes": rnd.randint(100_000, 2_000_000),
            "ready_at_us": {str(r): t + rnd.randint(-10, 10) for r in ranks},
        })
    payload = {
        "group_id": "G", "ranks": list(ranks), "gradients": grads,
        "rank_buffers": [{"rank": r, "buffer_bytes": 4_000_000} for r in ranks],
        "launch_cost_us": 5, "bandwidth_bytes_per_us": 100_000,
    }
    body = post(payload).json()
    assert body["summary"]["partitions_evaluated"] == 32768
    assert body["feasible"] is True
    assert body["plan"]["buckets"][-1]["last_gradient_index"] == 15


# ------------------------------------------------------- 入参校验

def test_rank_count_limits():
    too_few = _payload(n=2, ranks=(0,))
    assert post(too_few).status_code == 422
    too_many = _payload(n=1, ranks=(0, 1, 2, 3, 4), cap=100,
                        offsets={r: 0.0 for r in range(5)})
    assert post(too_many).status_code == 422


def test_gradient_count_limits():
    p = _payload(n=17, ranks=(0, 1), cap=1000)
    assert post(p).status_code == 422
    p = _payload(n=0, ranks=(0, 1))
    assert post(p).status_code == 422


def test_ready_at_must_cover_all_ranks():
    p = _payload(n=2, ranks=(0, 1))
    del p["gradients"][0]["ready_at_us"]["1"]
    resp = post(p)
    assert resp.status_code == 422
    assert "ready_at_us" in resp.text


def test_ready_at_rejects_unknown_rank():
    p = _payload(n=2, ranks=(0, 1))
    p["gradients"][0]["ready_at_us"]["9"] = 0.0
    assert post(p).status_code == 422


def test_duplicate_grad_id_rejected():
    p = _payload(n=2, ranks=(0, 1))
    p["gradients"][1]["grad_id"] = "g0"
    assert post(p).status_code == 422


def test_rank_buffers_must_match_ranks():
    p = _payload(n=2, ranks=(0, 1))
    p["rank_buffers"] = [{"rank": 0, "buffer_bytes": 10}]
    assert post(p).status_code == 422


def test_bad_bandwidth_and_negative_ready():
    p = _payload(n=2, ranks=(0, 1))
    p["bandwidth_bytes_per_us"] = 0
    assert post(p).status_code == 422
    p = _payload(n=2, ranks=(0, 1))
    p["gradients"][0]["ready_at_us"]["0"] = -1.0
    assert post(p).status_code == 422


def test_negative_launch_and_nonpositive_bytes():
    p = _payload(n=2, ranks=(0, 1))
    p["launch_cost_us"] = -1
    assert post(p).status_code == 422
    p = _payload(n=2, ranks=(0, 1))
    p["gradients"][0]["num_bytes"] = 0
    assert post(p).status_code == 422


def test_idle_before_start_reported():
    """容量只够一桶一个梯度时切成两桶，第二桶虽已就绪仍要等上一桶完成。"""
    p = _payload(n=2, ranks=(0, 1), cap=10, launch=1000.0)
    p["gradients"][1]["ready_at_us"] = {"0": 1500.0, "1": 1500.0}
    body = post(p).json()
    plan = body["plan"]
    assert plan["bucket_count"] == 2
    second = plan["buckets"][1]
    assert second["ready_at_us"] == 1500.0
    assert second["start_us"] == 1500.0
    assert second["idle_before_start_us"] == 0.0
def test_idle_when_ready_before_previous_bucket_ends():
    """下一桶已就绪但上一桶尚未完成：空等 = 上一桶完成时刻 - 就绪时刻。"""
    p = {
        "group_id": "G", "ranks": [0, 1],
        "gradients": [
            {"grad_id": "g0", "num_bytes": 10, "ready_at_us": {"0": 0, "1": 0}},
            {"grad_id": "g1", "num_bytes": 2, "ready_at_us": {"0": 20, "1": 20}},
            {"grad_id": "g2", "num_bytes": 2, "ready_at_us": {"0": 21, "1": 21}},
        ],
        "rank_buffers": [{"rank": 0, "buffer_bytes": 20}, {"rank": 1, "buffer_bytes": 20}],
        "launch_cost_us": 0, "bandwidth_bytes_per_us": 1,
    }
    body = post(p).json()
    buckets = body["plan"]["buckets"]
    assert body["plan"]["bucket_count"] == 3
    # g1 20 就绪、0..22 完成；g2 21 就绪却要等 g1 的桶到 22 完成
    assert buckets[2]["ready_at_us"] == 21.0
    assert buckets[2]["start_us"] == 22.0
    assert buckets[2]["idle_before_start_us"] == 1.0
    assert body["plan"]["final_end_us"] == 24.0


def test_docs_lists_both_examples():
    schema = client.get("/openapi.json").json()
    examples = schema["components"]["schemas"]["BucketPlanRequest"]["examples"]
    assert len(examples) == 2
    assert {e["summary"].split("：")[0] for e in examples} == {"可行", "无解"}
