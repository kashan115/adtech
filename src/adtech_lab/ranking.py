from __future__ import annotations

import numpy as np

from adtech_lab.auction import Ad, RankedAd
from adtech_lab.common import positive, sigmoid
from adtech_lab.data import encode_records, synthetic_records


def expected_cpm(ad: Ad, p_ctr: float, p_cvr_given_click: float) -> float:
    if ad.billing == "cpm":
        return ad.bid_usd
    if ad.billing == "cpc":
        return 1000 * p_ctr * ad.bid_usd
    return 1000 * p_ctr * p_cvr_given_click * ad.bid_usd


def rank_candidates(
    ads: list[Ad],
    p_ctr: np.ndarray,
    p_cvr_given_click: np.ndarray,
    conversion_value_usd: float = 50.0,
) -> list[RankedAd]:
    positive(conversion_value_usd, "conversion_value_usd", allow_zero=True)
    if np.asarray(p_ctr).shape != (len(ads),) or np.asarray(p_cvr_given_click).shape != (len(ads),):
        raise ValueError("Each candidate requires exactly one CTR and conditional CVR probability")
    candidates = [
        RankedAd(
            ad,
            float(ctr),
            float(cvr),
            expected_cpm(ad, float(ctr), float(cvr)),
            float(ctr * cvr * conversion_value_usd),
        )
        for ad, ctr, cvr in zip(ads, p_ctr, p_cvr_given_click, strict=True)
    ]
    return sorted(
        candidates, key=lambda candidate: (-candidate.expected_cpm_usd, candidate.ad.ad_id)
    )


def ranking_demo(
    count: int = 100,
    seed: int = 42,
    ctr_checkpoint: str | None = None,
    cvr_checkpoint: str | None = None,
    candidate_ids: list[int] | None = None,
) -> dict:
    if count < 1:
        raise ValueError("Candidate count must be positive")
    if bool(ctr_checkpoint) != bool(cvr_checkpoint):
        raise ValueError("Supply both CTR and CVR checkpoints, or neither for the analytical demo")
    ids = list(range(count)) if candidate_ids is None else candidate_ids
    if len(ids) != count or len(set(ids)) != len(ids):
        raise ValueError("Candidate IDs must be unique and match the requested count")
    rng = np.random.default_rng(seed)
    ads = [
        Ad(
            ad_id=f"ad-{ad_id:06d}",
            bid_usd=float(rng.uniform(0.5, 3)),
            billing="cpc",
            quality=float(rng.uniform(0.5, 1.0)),
            countries=("US",) if rng.random() < 0.9 else ("GB",),
            active=bool(rng.random() < 0.98),
            user_impressions=int(rng.integers(0, 7)),
        )
        for ad_id in ids
    ]
    records = synthetic_records(count, seed)
    if ctr_checkpoint is not None and cvr_checkpoint is not None:
        from adtech_lab.models import Predictor

        ctr_model, cvr_model = Predictor(ctr_checkpoint), Predictor(cvr_checkpoint)
        if ctr_model.target != "ctr" or cvr_model.target != "cvr":
            raise ValueError("CTR/CVR checkpoint targets do not match their ranking roles")
        p_ctr, p_cvr = ctr_model.predict(records), cvr_model.predict(records)
        source = {
            "kind": "trained_checkpoints_on_synthetic_candidate_features",
            "ctr": ctr_model.metadata,
            "cvr": cvr_model.metadata,
        }
    else:
        dense, _ = encode_records(records, 1024)
        p_ctr = sigmoid(-2 + 0.5 * dense[:, 0])
        p_cvr = sigmoid(-3 + 0.4 * dense[:, 1])
        source = {"kind": "analytical_synthetic_demo_not_trained"}
    return {
        "prediction_source": source,
        "candidate_count": count,
        "cvr_definition": "P(conversion | click, context)",
        "ranking_objective": "expected seller revenue in USD per 1000 impressions, before quality",
        "candidates": [candidate.to_dict() for candidate in rank_candidates(ads, p_ctr, p_cvr)],
    }
