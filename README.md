# MLOps Lab 6: ML Metadata (MLMD) Lineage, Caching and Failure Tracking

This lab builds on the **ML Metadata (MLMD) walkthrough lab** (Chicago Taxi data,
TFDV schema inference). The original notebook is kept in
[`original_lab/`](original_lab/C2_W3_Lab_1_MLMetadata.ipynb) for comparison.

The original lab recorded **one** step (a single "Data Validation" execution) in a
**throw-away in-memory** metadata store by hand, then followed one lineage edge.
This version turns MLMD into the backbone of a small, real data validation
pipeline: every step is recorded automatically, metadata survives between runs,
MLMD is used to **skip work that was already done** (caching), failures are
recorded, and lineage can be queried in both directions from the command line.

---

## 1. What changed compared to the original lab

| Area | Original lab | This lab |
|---|---|---|
| Metadata store | `fake_database` (in-memory, lost when the notebook stops) | **SQLite file** `workspace/metadata.sqlite`, persists across runs ([`src/metadata.py`](src/metadata.py) `connect`) |
| Pipeline steps recorded | 1 execution type (`Data Validation`) | **5 execution types**: `DataIngestion`, `StatisticsGen`, `SchemaGen`, `SchemaCuration`, `ExampleValidator`, 10 executions per run |
| Artifacts | `DataSet`, `Schema` (and an unused `statistics` type) | `DataSet` (with **sha256 fingerprint** and row count), `ExampleStatistics`, `Schema` (`inferred` vs `curated`), `ExampleAnomalies` (anomaly count, PASS/FAIL) |
| How records are written | Manual `put_artifacts`, `put_executions`, `put_events`, `put_attributions_and_associations` calls per step | One generic **`StepRunner`** that wraps any step and writes execution, events and context links atomically with `store.put_execution(...)` |
| Execution state | Custom string property set by hand (`RUNNING` then `COMPLETED`) | MLMD's built-in `last_known_state`: `RUNNING` -> `COMPLETE`, or **`FAILED` with the error message stored**, or **`CACHED`** |
| Caching | None | Before running a step, MLMD is asked whether a `COMPLETE` execution with the **same step, parameters and input artifacts** exists. If so, its outputs are reused and a `CACHED` execution is recorded instead of recomputing |
| Contexts | One `Experiment` context, linked to one artifact and one execution | A `Pipeline` context plus one **`PipelineRun` context per run** (linked as parent/child with `put_parent_contexts`). Every execution and artifact is attached to both |
| Event roles | Plain `DECLARED_INPUT` / `DECLARED_OUTPUT` | `INPUT` / `OUTPUT` events carrying the **port name** in `event.path` (`examples`, `statistics`, `schema`, `anomalies`) |
| Lineage queries | Notebook cells that assume the input event is `execution_events[0]` | [`src/lineage.py`](src/lineage.py) CLI: list runs, find failing validations and their **root datasets**, full **upstream trace**, **downstream impact analysis**, **Mermaid lineage graph** per run |
| Schema work | Inferred schema only | A recorded `SchemaCuration` step: TRAINING/SERVING environments (label `tips` not required at serving), `min` bounds for `fare`, `trip_miles`, `trip_seconds`, `min_domain_mass` for `company`, extra valid value `Prcard` for `payment_type` |
| Validation | None | `ExampleValidator` validates **eval** (TRAINING env) and **serving** (SERVING env) statistics against the curated schema |
| Scenarios | One manual walk-through | [`src/demo.py`](src/demo.py) runs 4 scenarios: clean run, **drifted serving data**, **missing input file**, identical re-run |
| Environment | Notebook with TF/TFDV assumed installed | Docker image with pinned versions, works the same on Windows, macOS and Linux |
| Tests | None | 6 `pytest` tests covering caching, partial re-execution, failure recording, lineage and impact ([`tests/test_pipeline.py`](tests/test_pipeline.py)) |

### What each change does

* **Persistent store.** Because the metadata lives in a SQLite file, a later run (or
  a later person) can ask questions about earlier runs without having the code or
  the notebook state that produced them.
* **Fingerprints + caching.** `DataIngestion` records a sha256 of each CSV. The
  cache key of every step is a hash of the step name, its parameters and the ids of
  its input artifacts. If the train file has not changed, its `DataSet` artifact is
  reused, so the downstream cache keys stay the same and `StatisticsGen`,
  `SchemaGen`, `SchemaCuration` are all reused from MLMD. Only the branch whose data
  changed is recomputed. A cached result is not reused if its output file was
  deleted from disk.
* **Failure tracking.** If a step raises, the execution is saved as `FAILED` with
  the exception text in its `error` property, so a broken run is visible in the
  store, not only in a terminal that has since been closed.
* **Run contexts.** Grouping executions by `PipelineRun` lets you ask "what happened
  in run X" and "which runs used artifact Y" (`get_contexts_by_artifact`).
* **Lineage tools.** Given a failing anomalies artifact, the tool walks `OUTPUT`
  and `INPUT` events back to the raw CSV files (including the exact sha256), and
  given a dataset it walks forward to every artifact derived from it. That answers
  the two classic MLMD questions: "where did this come from?" and "what is affected
  if this data was bad?".

> Note on MLMD 1.21: this version of `ml-metadata` removed the `filter_query`
> option of `ListOptions` (its ZetaSQL dependency was dropped; calling it raises
> `UnimplementedError`). The cache lookup and the failing-validation query
> therefore use `get_executions_by_type` / `get_artifacts_by_type` and filter on
> properties in Python.

---

## 2. Project layout

```
MLOps-Lab-6/
├── data/                     Chicago Taxi CSVs from the original lab
│   ├── train/data.csv        10,000 rows
│   ├── eval/data.csv         5,000 rows
│   └── serving/data.csv      100 rows (no `tips` label)
├── src/
│   ├── metadata.py           MLMD store, type registry, StepRunner (caching, states, contexts)
│   ├── pipeline.py           The 5 TFDV steps and the pipeline (CLI: python -m src.pipeline)
│   ├── lineage.py            Queries: runs, anomalies, trace, impact, graph (CLI: python -m src.lineage)
│   └── demo.py               One-command demo of 4 scenarios (default container command)
├── tests/test_pipeline.py    pytest suite (in-memory MLMD store, small data slices)
├── docs/                     Sample demo output and lineage graphs from a real run
├── original_lab/             The original notebook, unchanged, for comparison
├── Dockerfile                Python 3.11 image with pinned MLMD / TFDV
├── docker-compose.yml        Mounts ./workspace so results stay on your machine
├── requirements.txt          Pinned Python dependencies
└── pytest.ini
```

`workspace/` is created on first run and holds `metadata.sqlite`, all step outputs
and the generated lineage graphs. It is git-ignored.

---

## 3. What you need to install

`ml-metadata` only ships for Linux and macOS (there is no Windows build), and
TensorFlow Data Validation pulls in TensorFlow and Apache Beam. To make the lab run
identically on any computer, everything runs inside a Docker container. You only
install two programs:

| Tool | Version used | Why | Download |
|---|---|---|---|
| **Docker Desktop** (includes Docker Compose v2) | Docker Engine 29.x, Compose v2 (any Docker Desktop 4.x release works) | Runs the Linux container with Python and all libraries | https://www.docker.com/products/docker-desktop/ |
| **Git** | 2.x | Downloads this repository | https://git-scm.com/downloads |

Inside the container (installed automatically, you do not install these yourself):

| Package | Version |
|---|---|
| Python | 3.11 |
| ml-metadata | 1.21.0 |
| tensorflow-data-validation | 1.21.0 |
| tensorflow | 2.21.0 (pulled in by TFDV) |
| apache-beam[gcp] | 2.69.0 |
| protobuf | 6.33.x |
| pytest | 8.3.4 |

**Hardware/OS notes**

* Windows 10/11: Docker Desktop asks to enable **WSL 2** during installation.
  Accept it and restart if asked.
* Apple Silicon Macs (M1/M2/M3/M4): the image is built for `linux/amd64` (MLMD's
  Linux wheels are x86_64 only), so Docker runs it through emulation. It works, it
  is just slower. In Docker Desktop, enable *Settings -> General -> Use Rosetta for
  x86_64/amd64 emulation* if it is not already on.
* Disk: about **5 GB** free for the image (TensorFlow is large). First build
  downloads roughly 1.5 GB and takes 5 to 15 minutes depending on your connection.

---

## 4. Setup

1. **Install Docker Desktop** from the link above, start it, and wait until it
   says *Engine running* (whale icon in the system tray / menu bar).
2. **Install Git.**
3. Open a terminal (**PowerShell** on Windows, **Terminal** on macOS/Linux) and
   check both tools:

   ```bash
   docker --version
   docker compose version
   git --version
   ```

   Each command should print a version. If `docker compose version` fails, update
   Docker Desktop.
4. **Download the lab and enter the folder:**

   ```bash
   git clone https://github.com/GauravChoughule/MLOps-Lab-6.git
   cd MLOps-Lab-6
   ```
5. **Build the image** (only needed once, and again if `requirements.txt` or the
   `Dockerfile` changes):

   ```bash
   docker compose build
   ```

   Success ends with a line like `Image mlops-lab6 Built`.

All commands below are run from the `MLOps-Lab-6` folder and are the same on
Windows PowerShell, macOS and Linux.

---

## 5. Running the lab

### 5.1 One-command demo (recommended first)

```bash
docker compose run --rm lab
```

This **wipes `workspace/`** and runs four pipeline runs against one fresh metadata
store, then prints lineage reports. It takes about 30 seconds after the image is
built.

| Run | Input | What you should see |
|---|---|---|
| `run-1` | clean train/eval/serving | All 10 executions `COMPLETE`; eval and serving `PASS` |
| `run-2-drifted` | serving file with negative fares and an unseen `payment_type` (`Crypto`), generated into `workspace/serving_drifted.csv` | Only the 3 serving steps run (`COMPLETE`); the other 7 are `CACHED`; serving validation `FAIL` with 2 anomalies |
| `run-3-missing` | serving path that does not exist | train/eval steps `CACHED`, serving `DataIngestion` recorded as `FAILED` with the error; run stops |
| `run-4-rerun` | same inputs as `run-1` | All 10 executions `CACHED`, nothing recomputed |

### 5.2 What a successful run looks like

Library start-up messages (TensorFlow `oneDNN`, `cuda drivers`, `IPython`,
`tf_record_iterator is deprecated`) are normal and can be ignored. The lab output
looks like this (ids and timestamps can differ; full copy in
[`docs/sample_output.txt`](docs/sample_output.txt)):

```
======================================================================
Pipeline run-1: baseline on clean data
======================================================================
  eval     PASS (0 anomalies)
  serving  PASS (0 anomalies)

======================================================================
Pipeline run-2-drifted: drifted serving data
======================================================================
  eval     PASS (0 anomalies)
  serving  FAIL (2 anomalies)

======================================================================
Pipeline run-3-missing: serving file missing
======================================================================
  run stopped: DataIngestion failed: [Errno 2] No such file or directory: 'data/serving/missing.csv'
...
======================================================================
Runs recorded in the metadata store
======================================================================
run-1            started 2026-12-07T00:14:19+00:00  10 executions (10 COMPLETE)
run-2-drifted    started 2026-12-07T00:14:26+00:00  10 executions (7 CACHED, 3 COMPLETE)
run-3-missing    started 2026-12-07T00:14:28+00:00  5 executions (4 CACHED, 1 FAILED)
    DataIngestion#25[FAILED]: FileNotFoundError: [Errno 2] No such file or directory: 'data/serving/missing.csv'
run-4-rerun      started 2026-12-07T00:14:28+00:00  10 executions (10 CACHED)

======================================================================
Failing validations and the data they came from
======================================================================
ExampleAnomalies#13(anomaly_count=2, split=serving, status=FAIL)
  file:     workspace/outputs/ExampleValidator/20/anomalies.pbtxt
  runs:     run-2-drifted
  root data: DataSet#1(num_rows=10000, split=train) data/train/data.csv sha256=ffeedcf63bfe
  root data: DataSet#11(num_rows=100, split=serving) workspace/serving_drifted.csv sha256=6848e33bb1ad

======================================================================
Upstream trace of artifact #13
======================================================================
ExampleAnomalies#13(anomaly_count=2, split=serving, status=FAIL)  <- ExampleValidator#20[COMPLETE]
    Schema#8(kind=curated)  <- SchemaCuration#8[COMPLETE]
        Schema#7(kind=inferred)  <- SchemaGen#7[COMPLETE]
            ExampleStatistics#2(split=train)  <- StatisticsGen#2[COMPLETE]
                DataSet#1(num_rows=10000, split=train)  <- DataIngestion#1[COMPLETE]
    ExampleStatistics#12(split=serving)  <- StatisticsGen#16[COMPLETE]
        DataSet#11(num_rows=100, split=serving)  <- DataIngestion#15[COMPLETE]

======================================================================
Impact analysis: everything derived from the train DataSet #1
======================================================================
...
Demo finished successfully.
```

The run is successful when the last line is **`Demo finished successfully.`** and
the run summary shows `10 COMPLETE`, `7 CACHED, 3 COMPLETE`, `4 CACHED, 1 FAILED`
and `10 CACHED`.

Afterwards, `workspace/` on your machine contains:

* `metadata.sqlite`: the MLMD store (open it with any SQLite viewer if you like)
* `outputs/<StepType>/<execution id>/`: `stats.pbtxt`, `schema.pbtxt`, `anomalies.pbtxt`
* `lineage_<run>.md`: a Mermaid lineage graph per run. Open it on GitHub, in VS Code
  (with a Mermaid preview extension) or paste the code block into
  https://mermaid.live. Green = `COMPLETE`, grey = `CACHED`, red = `FAILED`.
  Examples: [`docs/lineage_run-2-drifted.md`](docs/lineage_run-2-drifted.md),
  [`docs/lineage_run-3-missing.md`](docs/lineage_run-3-missing.md).

To see why the drifted serving data failed, open the anomalies file listed under
"Failing validations": it reports `fare` *Out-of-range values* and `payment_type`
*Unexpected string values*.

### 5.3 Running steps yourself

These commands add to the existing store in `workspace/`, so run the demo (or the
first pipeline command) first.

Run the pipeline under a new run name (each name can be used once):

```bash
docker compose run --rm lab python -m src.pipeline --run-name my-run --note "first manual run"
```

It prints every recorded execution with its state (`COMPLETE` or `CACHED`) and the
validation result per split. Use your own files with `--train`, `--eval`,
`--serving` (paths inside the container, for example put a CSV in `workspace/` and
pass `--serving workspace/my_serving.csv`).

Query the store:

```bash
docker compose run --rm lab python -m src.lineage runs
docker compose run --rm lab python -m src.lineage anomalies
docker compose run --rm lab python -m src.lineage trace 13
docker compose run --rm lab python -m src.lineage impact 1
docker compose run --rm lab python -m src.lineage graph --run my-run --out workspace/lineage_my-run.md
```

| Command | Answers |
|---|---|
| `runs` | Which runs exist, how many steps ran vs were cached vs failed, and the error of each failed step |
| `anomalies` | Which validations failed, in which runs, and which raw CSV files (with sha256) they trace back to |
| `trace <artifact_id>` | Full upstream tree: which executions and artifacts produced this artifact |
| `impact <artifact_id>` | Every artifact derived from this one (for example, everything to re-check if a dataset was bad) |
| `graph --run <name>` | Mermaid flowchart of all executions and artifacts in one run |

Artifact ids are printed as `Type#id`, for example `ExampleAnomalies#13` has id `13`.

Expected error cases (handled on purpose):

* Reusing a run name prints `error: A run named 'my-run' already exists in the store.`
* A missing input file prints `Run '...' stopped: DataIngestion failed: ...
  (recorded as FAILED ...)` and the failure shows up in `python -m src.lineage runs`.

### 5.4 Running the tests

```bash
docker compose run --rm lab python -m pytest -v
```

Expected result: `6 passed`. The tests use an in-memory MLMD store and the first
300 rows of each split, and check that:

1. a first run is all `COMPLETE` and an identical second run is all `CACHED` and returns the same artifacts,
2. changing only the serving file re-executes exactly 3 steps and the failure traces back to the new file and the train data,
3. a missing file is stored as a `FAILED` execution with the error text,
4. impact analysis from the train dataset reaches every validation result,
5. a duplicate run name is rejected,
6. a cached result whose output file was deleted is recomputed instead of reused.

### 5.5 Starting over / cleaning up

* `docker compose run --rm lab` always starts from an empty `workspace/`.
* To delete the results by hand, delete the `workspace` folder.
* To remove the Docker image: `docker image rm mlops-lab6`.

---

## 6. Optional: running without Docker (Linux or macOS only)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt     # needs a C++ compiler (g++ / Xcode tools) for pyfarmhash
python -m src.demo
python -m pytest
```

This does not work on native Windows because `ml-metadata` has no Windows build.
Use Docker (or WSL 2) there.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot connect to the Docker daemon` / `dockerDesktopLinuxEngine` not found | Start Docker Desktop and wait for *Engine running* |
| `no configuration file provided` | You are not in the `MLOps-Lab-6` folder; `cd` into it |
| Build is very slow on an Apple Silicon Mac | Expected (amd64 emulation); enable Rosetta emulation in Docker Desktop settings |
| `error: A run named ... already exists` | Pick a new `--run-name`, or rerun the demo to start fresh |
| Lots of TensorFlow log lines | Normal start-up messages; the lab output follows them |

---

## 8. How it works (short tour of the code)

* [`src/metadata.py`](src/metadata.py): `connect()` opens SQLite (or an in-memory
  store for tests). `register_types()` registers all artifact, execution and context
  types (idempotent). `StepRunner.run(step_type, fn, inputs, params)` computes the
  cache key, looks for a reusable `COMPLETE` execution, otherwise records `RUNNING`,
  runs `fn`, and records `COMPLETE` with output artifacts or `FAILED` with the error.
* [`src/pipeline.py`](src/pipeline.py): five small TFDV functions (ingest, statistics,
  infer schema, curate schema, validate) and `run_pipeline()`, which wires them
  together through `StepRunner`.
* [`src/lineage.py`](src/lineage.py): the `Lineage` class walks MLMD events
  (`producer`, `inputs_of`, `consumers`, `outputs_of`, `upstream`, `downstream`) and
  renders reports and Mermaid graphs.
* [`src/demo.py`](src/demo.py): creates the drifted serving file and runs the four
  scenarios plus every report.
