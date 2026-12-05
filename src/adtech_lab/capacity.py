from __future__ import annotations

import math

from adtech_lab.common import positive


def estimate_capacity(
    target_qps: float,
    qps_per_gpu: float,
    headroom: float,
    failures: int,
    gpu_hourly_cost: float,
    other_hourly_cost: float,
    successful_qps: float,
) -> dict:
    for name, value in [
        ("target_qps", target_qps),
        ("qps_per_gpu", qps_per_gpu),
        ("successful_qps", successful_qps),
    ]:
        positive(value, name)
    if not 0 < headroom <= 1 or failures < 0:
        raise ValueError("headroom must be in (0,1] and failures must be non-negative")
    positive(gpu_hourly_cost, "gpu_hourly_cost", allow_zero=True)
    positive(other_hourly_cost, "other_hourly_cost", allow_zero=True)
    active = math.ceil(target_qps / (qps_per_gpu * headroom))
    provisioned = active + failures
    hourly_cost = provisioned * gpu_hourly_cost + other_hourly_cost
    return {
        "inputs": {
            "target_qps": target_qps,
            "measured_slo_compliant_qps_per_gpu": qps_per_gpu,
            "usable_capacity_fraction": headroom,
            "tolerated_gpu_failures": failures,
            "gpu_hourly_cost_usd": gpu_hourly_cost,
            "other_hourly_cost_usd": other_hourly_cost,
            "successful_request_qps_for_cost": successful_qps,
        },
        "active_gpus_needed": active,
        "provisioned_gpus": provisioned,
        "hourly_total_usd": hourly_cost,
        "usd_per_million_successful_requests": hourly_cost * 1_000_000 / (successful_qps * 3600),
        "assumptions": [
            "User-supplied measurements/prices; not Azure pricing or a hardware benchmark",
            "Identical independent replicas; linear scaling must be verified under load",
            "QPS units and request batch/candidate counts must match throughout",
            "Node-level failures may remove multiple GPUs; reserve accordingly",
        ],
    }
