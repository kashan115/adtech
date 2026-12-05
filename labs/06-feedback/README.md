# Lab 6: streaming feedback and online features

**Current real-data track:** [replaying observed Criteo click labels](../../real-data-labs-walkthrough.html#lab6).
The 20,000 holdout impressions and 4,705 observed clicks produce 24,705 unique
events, with no conversion events. SQLite materializes them despite reversed
arrival order and duplicate replay. IDs/timestamps are generated; these are
historical row outcomes, not clicks caused by the current toy auction.
Counters do not update the static CTR model. [Local rerun commands](../REAL-DATA-LOCAL.md).

**Goal:** put impression, click, and conversion events through a durable log into
an idempotent online feature materialization. SQLite is the zero-service local
equivalent; Kafka is optional.

## Recorded office CPU walkthrough

Open [lab6-cpu-walkthrough.html](../../lab6-cpu-walkthrough.html) for the completed
local experiment, full event/feature examples, exact PowerShell commands, replay,
arrival-order traces, and recovery explanations.

Evidence is in `artifacts\lab6-cpu-office-20261009`:

- Published 119 synthetic events: 100 impressions, 18 clicks, 1 conversion.
- Consumed 25 events (22 impressions, 3 clicks), then restarted the CLI and
  consumed the remaining 94. Final smoothed CTR: `19 / 110`, about 17.27%.
- Exact append replay inserted zero events; a new audit cursor read 119 and
  applied zero. An independent database rebuilt the same counters.
- All six impression/click/conversion arrival orders ended at `(1, 1, 1)`.
- A task-owned child exited abruptly before commit; reopening showed no
  uncommitted feature/offset state, and recovery consumed both durable events.
- Conflicting appends rolled back. The separate `poison.sqlite` intentionally
  retains a blocked identity-conflict batch; the main database is drained.

The ad ID is the earlier auction winner, used only as an illustrative identifier.
No real impressions, payments, Kafka broker, or model training were involved.
The existing Lab 5 model is not automatically connected to these features.
Recorded databases are evidence; use the walkthrough's fresh-directory commands
for practice, not the recorded files.

## Fresh SQLite replay (2026-10-09)

From the repository root, this **separate** local run used no Kafka, Docker, or
Azure resources. These PowerShell commands refuse to reuse the destination:

```powershell
$run='artifacts\lab6-cpu-replay-20261009'
if (Test-Path $run) { throw "Destination already exists: $run" }
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
$cli='.\.venv\Scripts\adlab.exe'
$db="$run\feedback.sqlite"
$common=@('--transport','sqlite','--database',$db,'--user-id','lab6-replay-user-20261009','--ad-id','lab6-replay-ad-20261009')
$stages=@(
  @('publish','--impressions','30','--seed','42','--output',"$run\01-publish.json"),
  @('show','--output',"$run\02-before-consume.json"),
  @('consume','--max-events','12','--output',"$run\03-consume-first.json"),
  @('show','--output',"$run\04-partial-show.json"),
  @('consume','--max-events','100','--output',"$run\05-consume-rest.json"),
  @('show','--output',"$run\06-final-show.json"),
  @('consume','--group','replay-audit-20261009','--max-events','100','--output',"$run\07-audit-consume.json"),
  @('show','--output',"$run\08-after-audit.json")
)
foreach ($stage in $stages) {
  & $cli feedback $stage[0] @common $stage[1..($stage.Length-1)]
  if ($LASTEXITCODE -ne 0) { throw "feedback $($stage[0]) failed with $LASTEXITCODE" }
}
```

Publish appended 35 events (30 impressions, 5 clicks, 0 conversions).
The first show was cold; consuming 12 yielded `(10, 2, 0)`, offset 12,
backlog 23. The next 23 produced durable `(30, 5, 0)`, offset 35, backlog
zero, smoothed CTR `6/40 = 0.15`. A fresh audit cursor read 35 but applied
zero; counters and materialization time did not change. Re-appending the
**same stored event payloads** inserted zero, and the original cursor read
zero. After reopening SQLite, `event_log` and `processed_events` each had 35
rows, `impression_state` had 30, and both cursors were at 35. Verification
is recorded in `artifacts\lab6-cpu-replay-20261009\09-verification.json`;
the numbered JSON files and `feedback.sqlite` beside it are the run evidence.

The persisted replay and counters can be checked without overwriting reports:

```powershell
$py='.\.venv\Scripts\python.exe'
& $py -c 'import json,sys; from pathlib import Path; from adtech_lab.feedback import Event,FeedbackStore; p=Path(sys.argv[1]); s=FeedbackStore(p/"feedback.sqlite"); events=[Event.from_payload(r[0]) for r in s.connection.execute("SELECT payload FROM event_log ORDER BY seq")]; assert s.append(events)==0; assert s.consume()=={"read":0,"applied":0,"offset":35,"backlog":0}; s.connection.close(); s=FeedbackStore(p/"feedback.sqlite"); f=s.features("lab6-replay-user-20261009","lab6-replay-ad-20261009"); assert (f["impressions"],f["clicks"],f["conversions"])==(30,5,0); assert dict(s.connection.execute("SELECT name,last_seq FROM consumer_offsets"))=={"online-features-v1":35,"replay-audit-20261009":35}; s.connection.close(); print("durable counters and exact replay verified")' $run
& $py -m pytest -q tests\test_feedback.py
```

The replay check printed `durable counters and exact replay verified`;
focused feedback tests passed (`14 passed in 0.58s`). These are synthetic
lifetime features, not real attribution or an independently namespaced rebuild.

## Local durable stream

```powershell
adlab feedback publish --impressions 100
adlab feedback show
adlab feedback consume
adlab feedback show
```

The first `show` does not materialize pending events. The second reads persisted
features after consumption. `adlab feedback demo` combines publish/consume/show.
Each publish creates new synthetic impressions, so repeated demos increase counts.

`feedback.sqlite` holds an append-only log, consumer offset, deduplication state,
per-impression lifecycle, and online features. Event IDs are immutable; conflicting
replays fail. There is at most one counted click and conversion per impression.
Counts are lifetime counts, not 5-minute/24-hour windows.

Clicks arriving before impressions remain pending. Conversions count only after
both impression and click arrive. A repeated event or a different event ID for the
same lifecycle stage does not double-count. Offsets, dedup state, and aggregate
updates share a database transaction, so a crash rolls them back together.
Here `applied` counts newly processed event IDs, not counter increments.
Consumer names have separate cursors, but deduplication, lifecycle, and aggregate
state are shared within a database. Changing `--group` does not create an
independent feature namespace; use a new database for a full independent rebuild.

`show` exposes lifetime counts, event age, materialization time, and a smoothed CTR
with a Beta(1,9) prior. Missing keys explicitly report a cold start. The schema is
for synthetic IDs; do not place real personal information into the sample store.
A pending click/conversion can produce `found=true` with zero counted impressions.
Event age is the read time minus the maximum processed event timestamp for that
key, not per-event processing latency or proof of zero backlog. Ingestion-time
history, event-time windows, attribution windows, retention, and watermarks are
not implemented.

## Kafka transport

Requires Docker and the `kafka` extra. The local single-node broker is deliberately
plaintext and reachable only through a loopback-published port.

```powershell
python -m pip install -e ".[kafka]"
docker compose --profile kafka up -d --wait
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:29092 --create --if-not-exists --topic ad-events --partitions 3 --replication-factor 1
adlab feedback publish --transport kafka --impressions 1000
adlab feedback consume --transport kafka --idle-seconds 10 --max-events 10000
adlab feedback show
docker compose --profile kafka stop kafka
```

Producer records are keyed by user ID. Delivery failures are surfaced. Consumers
disable automatic commits, update the SQLite feature store transactionally, and
only then commit Kafka offsets. This gives **at-least-once delivery with idempotent
feature effects**, not a distributed exactly-once transaction. Poison events stop
consumption without acknowledging that event; a dead-letter policy is an exercise.
The bounded CLI consumer exits after its event limit or idle interval; it is not
installed as a permanent daemon.
The Kafka adapter calls `apply` directly: the broker holds the input log/offsets;
it does not also append those messages to SQLite's local `event_log`. Independent
local databases across multiple workers are not automatically one complete
distributed feature view; state ownership and recovery require a separate design.

For a remote authorized broker, configure `KAFKA_BOOTSTRAP_SERVERS`,
`KAFKA_SECURITY_PROTOCOL`, `KAFKA_SASL_MECHANISM`, `KAFKA_SASL_USERNAME`,
`KAFKA_SASL_PASSWORD`, and optionally `KAFKA_SSL_CA_LOCATION` outside source control.
Do not reuse the local plaintext configuration for Azure or production.

## Close the learning loop

```text
Events -> durable log -> online feature materializer -> low-latency feature reads
                    \-> data lake -> attribution/label maturation
                                  -> point-in-time joins -> train/evaluate
                                  -> registry -> canary -> model serving
```

This scaffold implements the log/materializer and a separate feature-read method.
It does **not** silently inject new counters into the 13-field trained model or
automatically retrain on events. Add a versioned feature definition, historical
point-in-time extraction, matching serving transforms, and model evaluation first.

## Exercises

1. Replay events, reverse their arrival order, and interrupt consumption. Verify
   counts and offset atomicity with `tests\test_feedback.py`.
2. Add event-time windows, watermarks, late-event policy, dedup retention, and a
   backfill flow. Unbounded event/dedup tables in this lab need lifecycle management.
3. Define conversion attribution and a label-maturity window. Today's click can
   affect online features immediately; tomorrow's model needs matured labels,
   unbiased joins, training, evaluation, registration, and safe rollout.
4. Explain why an online feature lookup must not query a data lake in the ad
   request's critical path, and how mismatched transforms cause training-serving skew.
