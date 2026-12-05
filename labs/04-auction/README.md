# Lab 4: eligibility, quality, and auction rules

**Current real-data track:** [connected auction examples and price trace](../../real-data-labs-walkthrough.html#lab4).
The unchanged real-feature ranking feeds first-price, second-price, no-quality
and no-fill cases. Model CTR is learned from Criteo; identities, bids, country,
quality and eligibility attributes are simulated. The current floor is USD 0.50
unadjusted CPM, distinct from the historical recording below.
[Local rerun commands](../REAL-DATA-LOCAL.md).

**Goal:** implement a deterministic single-slot, quality-adjusted toy auction
with configurable first-price and second-price settlement.

Open [the completed CPU walkthrough](../../lab4-cpu-walkthrough.html) for actual
inputs, outputs, formulas, comparisons, and the saved evidence.

## Completed office CPU experiment

The recorded run uses the unchanged 100-candidate trained-model output from
`artifacts\lab3-cpu-office-20261009\ranking.json`. It does not retrain models,
repeat retrieval, or load PyTorch. The existing environment is sufficient.

With country US, an **unadjusted USD 1 CPM floor**, quality exponent 1, and
score increment 0:

| Measurement | Recorded result |
| --- | --- |
| Candidates / eligible / rejected | 100 / 64 / 36 |
| Frequency-cap flags / country flags | 32 / 7, including 3 overlapping ads |
| Excluded Lab 3 leader | `ad-069166`: 5 impressions at a cap of 5 |
| Winner under both rules | `ad-035871` |
| Quality-adjusted runner-up | `ad-007032` |
| First-price CPM | USD 937.069669 |
| Second-price CPM | USD 726.570952 |

The winner's raw expected CPM is 937.069669 and quality is 0.7026333549.
The runner-up's weighted score is 510.5129858971. Divide that score by the
**winner's** quality factor to obtain the second-price threshold. Neither the
baseline floor nor bid cap binds. Saved calculations use full precision.

### Linked CPU replay using the newer Lab 3 ranking (2026-10-09)

This separate experiment takes the [100-candidate Lab 3 replay ranking](../../artifacts/lab3-cpu-replay-20261009/ranking.json)
as input, rather than the older office-workshop snapshot above. Country is US,
the unadjusted floor is USD 1 CPM, quality exponent is 1, and the score
increment is 0. Neither command retrains models or uses a GPU.

```powershell
.\.venv\Scripts\python.exe -m adtech_lab auction --candidates .\artifacts\lab3-cpu-replay-20261009\ranking.json --country US --rule first-price --floor-cpm 1 --quality-exponent 1 --score-increment 0 --output .\artifacts\lab4-cpu-replay-20261009\first-price.json
.\.venv\Scripts\python.exe -m adtech_lab auction --candidates .\artifacts\lab3-cpu-replay-20261009\ranking.json --country US --rule second-price --floor-cpm 1 --quality-exponent 1 --score-increment 0 --output .\artifacts\lab4-cpu-replay-20261009\second-price.json
```

| Measurement | This run |
| --- | ---: |
| Candidates / eligible / rejected | 100 / 64 / 36 |
| Winner (both rules) | `ad-099692` |
| Quality-adjusted runner-up | `ad-035871` |
| [First-price clearing CPM](../../artifacts/lab4-cpu-replay-20261009/first-price.json) | USD 1,365.573419 |
| [Second-price clearing CPM](../../artifacts/lab4-cpu-replay-20261009/second-price.json) | USD 1,303.874178 |

The Lab 3 seller-rank leader `ad-035871` becomes the runner-up once quality is
applied; it is **not** the winner here. Independently checked the 64/36 split,
winner, quality-weighted runner-up threshold, first-price bid, and second-price
cap/floor arithmetic against the saved reports. An in-memory all-inactive
scenario produced no fill. The targeted ranking/auction test file passed
(23 tests). These prices are educational eCPM conversions, not actual CPC
charges; no budget is reserved or deducted. Use new output paths to preserve
this run if replaying the commands.

### Replay without overwriting the recorded results

Run from `C:\Users\kkashanjat\ADTECH`:

```powershell
$saved = '.\artifacts\lab4-cpu-office-20261009'
$candidatesPath = "$saved\auction-input.json"
$rerun = ".\artifacts\lab4-rerun-$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\adlab.exe auction --candidates $candidatesPath --country US --rule first-price --floor-cpm 1 --quality-exponent 1 --score-increment 0 --output "$rerun\first-price.json"
.\.venv\Scripts\adlab.exe auction --candidates $candidatesPath --country US --rule second-price --floor-cpm 1 --quality-exponent 1 --score-increment 0 --output "$rerun\second-price.json"
```

`auction-input.json` is a byte-identical copy of the Lab 3 report. The auction
consumes stored `expected_cpm_usd`; editing a CPC bid or CTR field alone does not
recompute that value. Keep ranked records consistent by recalculating value
upstream. Quality is applied once here, not already baked into expected CPM.

### Controlled changes

The saved `scenarios.json` contains 25 cases with full configuration and
replayable snapshot overrides or handcrafted input records, plus five expected
invalid-input errors.

- Exponents 0, 1, and 2 retain the winner but change its runner-up and price.
  Exponent 3 changes the winner to `ad-062991`.
- Raising the raw floor to USD 700 removes the original runner-up and **reduces**
  the second price from 726.570952 to 700. This rule's price is not necessarily
  monotonic in the floor because eligibility changes before quality competition.
- Floor 900 leaves one eligible bidder at a price of 900. Floor 1000 gives no fill.
- Deactivating the baseline winner, exhausting its budget, or setting its
  impressions to its cap independently gives 63 eligible ads and winner
  `ad-007032`, at 608.333953 CPM.
- A tiny positive budget still passes. Repeated calls neither reserve budget nor
  increment frequency; these are snapshot checks, not affordability or accounting.

### Evidence and timing

Files under `artifacts\lab4-cpu-office-20261009`:

| File | Contents |
| --- | --- |
| `auction-input.json` | All 100 unchanged Lab 3 records |
| `first-price.json`, `second-price.json` | Actual CLI outcomes |
| `eligibility.csv`, `eligible-order.csv` | All 100 audited rows / 64 eligible rows |
| `price-trace.json` | Winner, runner-up, normalization, floor and cap |
| `scenarios.json` | All cases, their inputs/configurations, and expected errors |
| `analysis.json` | Audit, environment, source hashes, and all 2,000 timing samples |
| `analyze_auction.py` | Persistent replay and evidence-generation script |

The resident-object second-price microbenchmark used 100 warmups and 2,000 serial
repetitions: mean **0.073 ms**, p99 **0.129 ms**, approximately **13,717.34 replays/s**.
This excludes loading, predictions, retrieval, networking, queues, and accounting.
It repeats one snapshot and is not production capacity. Do not add independently
measured p99 values to claim an end-to-end p99.

The following replaces derived evidence and timings after checking the original
Lab 3 report and baseline CLI outputs; it does not replace those inputs/results.
Copy the folder first to retain the current timing snapshot. The HTML is static.

```powershell
.\.venv\Scripts\python.exe .\artifacts\lab4-cpu-office-20261009\analyze_auction.py
```

## Independent analytical toy path

These original starter commands create different analytical candidates, not the
recorded trained-model handoff:

```powershell
adlab rank
adlab auction --candidates .\artifacts\ranking.json --rule first-price --floor-cpm 1 --output .\artifacts\first-price.json
adlab auction --candidates .\artifacts\ranking.json --rule second-price --quality-exponent 1 --floor-cpm 1 --output .\artifacts\second-price.json
```

## Rules and units

The library rejects inactive ads, country mismatches, exhausted budgets, frequency
cap violations, and bids below the **unadjusted CPM floor**. It records each reason,
rejects duplicate IDs, and resolves equal scores by ascending ad ID. A no-fill
auction returns a null winner and price; it is a legitimate outcome, not an error.

```text
qualityFactor = quality ** qualityExponent
score = expectedCPM * qualityFactor
firstPriceCPM = winningExpectedCPM
secondPriceCPM = min(winningExpectedCPM,
                    max(floorCPM, (runnerUpScore + scoreIncrement) / winnerQualityFactor))
```

With one bidder and zero increment, the second price is the floor. The default
increment is zero; increasing it is an explicit toy tie/rounding rule. A quality
exponent of zero removes quality weighting. Prices cannot exceed the winner's
effective bid. Quality must be finite and positive.

With a positive increment, even a lone bidder may pay above the floor; the
increment is normalized by the winner's quality factor. The bid cap can prevent
a strict score increment from being attained. A zero-bid, zero-floor allocation
has a winner and price 0; it is not the same as a null/no-fill result.

## Boundaries

This auction settles **converted eCPM units**, not actual CPC/CPA payment events.
Budget checks are eligibility checks on a snapshot; no atomic budget reservation
or deduction occurs, and a positive balance is not proof of affordability.
A production implementation needs a separate accounting
ledger, pacing, concurrency-safe reservations, privacy/consent checks, creative
policies, fraud controls, timeout handling, and contracts for bid currencies.
Do not claim truthfulness or production GSP properties for this simplified rule.

DSP candidate ranking and exchange auctions are different stages: a DSP may
choose one ad and submit one bid, while the exchange compares DSP bids. This
local auction reuses ranked candidate records to teach mechanics; it does not
implement the SSP or multiple DSPs.

## Exercises

1. Set all candidates inactive and verify no fill.
2. Give the highest raw bid a poor quality factor and observe the new winner.
3. Check floors, single-bidder pricing, equal-score ties, zero bids, and exhausted
   budgets. Use `tests\test_ranking_auction.py` as executable examples.
4. Add consent and creative-category eligibility **before** expensive scoring,
   and preserve final eligibility checks before allocation.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_ranking_auction.py tests\test_cli.py
```

Reference: [IAB OpenRTB specification repository](https://github.com/InteractiveAdvertisingBureau/openrtb2.x).
