# Ad Platform Lab Preparation

**Status:** CPU Labs 1-7 and the Lab 8 local architecture/capacity exercise complete. No Azure deployment requested or performed.

## Scope

Create a new, local-first Python learning project for Labs 1-8. This is a
starter implementation, not a production advertising exchange.

| Lab | Deliverable |
| --- | --- |
| 1 | Criteo parsing, reproducible sample data, logistic/MLP/DLRM-style CTR training and CPU/CUDA measurements |
| 2 | Synthetic ads/users, FAISS retrieval, exact-neighbor recall and performance measurements |
| 3 | CTR and conditional CVR scoring with unit-explicit expected value |
| 4 | Eligibility and configurable quality-adjusted first/second-price auctions |
| 5 | PyTorch HTTP serving, batch benchmarks, ONNX/TensorRT/Triton integration |
| 6 | Durable local event stream, optional Kafka transport, idempotent online feature updates |
| 7 | Multiple workers, load generation, bounded queues and failure/slow-worker experiments |
| 8 | Azure service mapping, deployment prerequisites and capacity/cost exercises |

## Boundaries

- CPU execution is the default; CUDA, FAISS, Kafka, and TensorRT are opt-in.
- Real Criteo data must be supplied by the learner after reviewing its terms.
- Synthetic data and measurements are explicitly distinguished from real data.
- No automatic dataset download, infrastructure provisioning, cloud login,
  public endpoint creation, or GPU purchase.
- No subscription, location, SKU, or deployment recipe is selected.
- Azure resource inventory: zero resources to deploy. Quota checks and
  deployment validation are not applicable to this documentation-only mapping.
- A future Azure deployment requires separate approval, subscription/region
  selection, quota checks, infrastructure preparation, and validation.

## Implementation

- Python package under `src`, per-lab guides under `labs`, shared tests.
- Optional dependency groups keep heavyweight tooling separate.
- New reports and generated datasets/checkpoints live under ignored folders;
  selected synthetic recordings are preserved in the published project.
- Docker assets support optional local Kafka and inference experiments.

## Progress

- [x] Inspect workspace: empty, new project.
- [x] Establish local-only scope and Azure mapping boundary.
- [x] Approve the implementation scope (user approved the local-first proposal).
- [x] Generate the package, lab guides and optional integration assets.
- [x] Exercise the available local paths and automated checks.
- [x] Record hardware/tooling limitations without inventing benchmark results.

## Lab 8 continuation

The user requested "lab 8 now" after the recorded CPU labs. Continue the already
approved local-only scope: map the existing components to Azure and execute the
capacity/economics worksheet without signing in or creating cloud resources.

- Inspect the existing calculator and preserve the earlier recorded artifacts.
- Record reproducible, explicitly illustrative capacity/cost scenarios; separate
  hypothetical GPU inputs from the measured CPU evidence.
- Explain complete request units, reserve GPUs versus node/zone failure domains,
  successful throughput versus SLO goodput, and costs at lower average traffic.
- Build an offline HTML walkthrough with complete inputs, outputs, commands,
  architecture, service references, training/feedback paths, and deployment gates.
- Check arithmetic, documented commands, navigation, accessibility, and offline
  reading. No Azure SDK, IaC generation, subscription inventory, quota query,
  deployment validation, deployment, or Azure charge is part of this exercise.

| Decision | Approved boundary |
| --- | --- |
| Mode | MODIFY the existing local learning project |
| Recipe | None: architecture documentation and local arithmetic only |
| Azure context | No subscription, region, resource group, SKU, or identity selected |
| Planned resources | Zero |
| Cost inputs | Illustrative USD rates, not a quote or an Azure bill |
| Deployment approval | Not requested or granted |
| Future deployment | Separate prepare -> validate -> deploy task with explicit approval |

The completed local exercise is recorded in
`artifacts\lab8-local-office-20261009` and explained in
`lab8-azure-walkthrough.html`. It includes ten calculator scenarios, six rejected
invalid inputs, node/zone survivor arithmetic, workload/event units, and complete
practice commands. The commands were replayed into separate output folders and
the original source/artifact checksums remained unchanged. The HTML supports
desktop/mobile layouts, keyboard interaction, offline reading, and print.
These are local software/documentation checks, not Azure deployment validation.
Zero Azure resources were created.

## Initial scaffold execution history

The following observations describe the original scaffold run, not the current
CPU environment. The Lab 1-7 walkthroughs supersede its dependency and execution
limitations; GPU, Kafka broker, multi-node, and Azure deployment remain unperformed.

- The dependency-light retrieval/ranking/auction/feedback demo produces persistent
  JSON, NumPy datasets and SQLite state under `artifacts`.
- The NumPy exact baseline persisted 100,000 ad and 10,000 user embeddings
  (64 dimensions) under `artifacts\retrieval-numpy-100k`. Recall@100 was 1.0 on
  200 evaluated users. This is an exact-baseline smoke run, not a FAISS benchmark.
- Ruff formatting and lint checks passed. The available suite passed 38 tests;
  the PyTorch test module and FAISS integration test were skipped for missing
  dependencies. All nine guide link sets and twelve CLI help paths were checked.
- Local core and HTTP/queue/load-generator tests run with the available Python
  packages. The shared global installation has incompatible FastAPI 0.115.0 and
  Starlette 1.0.0. HTTP checks used unmodified upstream Starlette 0.38.6 source in
  a process-local import path; no global packages were changed.
- PyPI package downloads failed with TLS handshake errors using both pip and uv.
  PyTorch, FAISS, ONNX Runtime and Kafka client dependencies could not be restored.
  Their optional tests are not evidence of completed integration execution.
- No Docker or NVIDIA tools were detected. Criteo data was not downloaded.
  CUDA/RTX 4090, TensorRT, Triton, Kafka broker, and real multi-worker model
  experiments have not been run on this machine.
- Azure is a documentation-only mapping. No subscription was queried, no
  resources were provisioned, and no Azure deployment validation is claimed.
- A real cloud deployment remains a separate prepare -> validate -> deploy task
  requiring approved subscription, region, quotas, identity, network and budget.
