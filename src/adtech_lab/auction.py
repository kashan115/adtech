from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from adtech_lab.common import positive


@dataclass(frozen=True)
class Ad:
    ad_id: str
    bid_usd: float
    billing: Literal["cpc", "cpa", "cpm"] = "cpc"
    quality: float = 1.0
    countries: tuple[str, ...] = ("US",)
    active: bool = True
    remaining_budget_usd: float = 100.0
    frequency_cap: int = 5
    user_impressions: int = 0

    def __post_init__(self) -> None:
        if not self.ad_id or self.billing not in {"cpc", "cpa", "cpm"}:
            raise ValueError("Ad ID and supported billing type are required")
        positive(self.bid_usd, "bid_usd", allow_zero=True)
        positive(self.quality, "quality")
        positive(self.remaining_budget_usd, "remaining_budget_usd", allow_zero=True)
        if self.frequency_cap < 0 or self.user_impressions < 0:
            raise ValueError("Frequency cap and impression count cannot be negative")


@dataclass(frozen=True)
class RankedAd:
    ad: Ad
    p_ctr: float
    p_cvr_given_click: float
    expected_cpm_usd: float
    advertiser_value_per_impression_usd: float

    def __post_init__(self) -> None:
        for name, value in [("p_ctr", self.p_ctr), ("p_cvr", self.p_cvr_given_click)]:
            positive(value, name, allow_zero=True)
            if value > 1:
                raise ValueError(f"{name} must be <= 1")
        positive(self.expected_cpm_usd, "expected_cpm_usd", allow_zero=True)
        positive(
            self.advertiser_value_per_impression_usd,
            "advertiser_value_per_impression_usd",
            allow_zero=True,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> RankedAd:
        return cls(**{**value, "ad": Ad(**value["ad"])})


def ineligibility_reasons(ad: Ad, country: str) -> list[str]:
    reasons = []
    if not ad.active:
        reasons.append("inactive")
    if country not in ad.countries:
        reasons.append("country")
    if ad.remaining_budget_usd <= 0:
        reasons.append("budget_exhausted")
    if ad.user_impressions >= ad.frequency_cap:
        reasons.append("frequency_cap")
    return reasons


def run_auction(
    candidates: list[RankedAd],
    *,
    country: str = "US",
    rule: str = "second-price",
    floor_cpm_usd: float = 0.5,
    quality_exponent: float = 1.0,
    score_increment: float = 0.0,
) -> dict:
    if rule not in {"first-price", "second-price"}:
        raise ValueError("Auction rule must be first-price or second-price")
    for name, value in [
        ("floor", floor_cpm_usd),
        ("quality_exponent", quality_exponent),
        ("score_increment", score_increment),
    ]:
        positive(value, name, allow_zero=True)
    ids = [candidate.ad.ad_id for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate candidate ad IDs")
    eligible: list[tuple[RankedAd, float, float]] = []
    rejected = {}
    for candidate in candidates:
        reasons = ineligibility_reasons(candidate.ad, country)
        if candidate.expected_cpm_usd < floor_cpm_usd:
            reasons.append("below_floor")
        if reasons:
            rejected[candidate.ad.ad_id] = reasons
            continue
        factor = candidate.ad.quality**quality_exponent
        positive(factor, "quality factor")
        score = candidate.expected_cpm_usd * factor
        positive(score, "quality-adjusted score", allow_zero=True)
        eligible.append((candidate, score, factor))
    eligible.sort(key=lambda item: (-item[1], item[0].ad.ad_id))
    result = {
        "rule": rule,
        "country": country,
        "floor_cpm_usd": floor_cpm_usd,
        "quality_exponent": quality_exponent,
        "eligible_count": len(eligible),
        "rejected": rejected,
        "winner": None,
        "clearing_cpm_usd": None,
        "settlement": "educational eCPM conversion, not real CPC/CPA billing",
    }
    if not eligible:
        return result
    winner, score, factor = eligible[0]
    if rule == "first-price":
        price = winner.expected_cpm_usd
    else:
        runner_score = eligible[1][1] if len(eligible) > 1 else 0
        price = min(
            winner.expected_cpm_usd,
            max(floor_cpm_usd, (runner_score + score_increment) / factor),
        )
    result.update(
        winner=winner.ad.ad_id,
        winner_score=score,
        winner_unadjusted_cpm_usd=winner.expected_cpm_usd,
        clearing_cpm_usd=price,
        price_per_impression_usd=price / 1000,
    )
    return result
