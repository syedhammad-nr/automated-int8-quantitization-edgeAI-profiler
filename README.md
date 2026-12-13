# EdgeQuant Studio — Automated INT8 Quantization & Edge AI Optimization Profiler

A local, offline-first engineering application that **really** quantizes ONNX models to INT8 with ONNX Runtime, benchmarks them
against the FP32 original under identical conditions, analyses the graph operator by operator, and produces evidence-based
recommendations and PDF reports.

> **Scientific honesty is a design rule, not a slogan.** INT8 does not always make a model faster. Every number in the UI, the
> database and the reports is measured from a real file or a real run; missing data is shown as *unavailable* and never replaced
> by an estimate, and measurements taken on a PC are never presented as measurements on an edge device.

* No paid APIs, no cloud, no telemetry, no accounts. Runs on `localhost` only.
* Windows 10/11 first. Developed and verified on **Windows 11 + Python 3.14.7** (see [Verified environment](#verified-environment)).
* UI styled from the supplied *Stitch* design export (Material-style dark tokens, Geist + JetBrains Mono, electric-cyan / violet accents).

---

## Table of contents

1. [Problem statement, motivation, objectives](#1-problem-statement-motivation-objectives)
2. [Features](#2-features)
3. [Screenshots](#3-screenshots)
4. [Installation (Windows)](#4-installation-windows)
5. [Running, testing, sample workflow](#5-running-testing-sample-workflow)
6. [System architecture](#6-system-architecture)
7. [Quantization theory](#7-quantization-theory)
8. [Benchmark methodology & metric formulas](#8-benchmark-methodology--metric-formulas)
9. [Recommendation methodology](#9-recommendation-methodology)
10. [Data formats](#10-data-formats)
11. [Security model](#11-security-model)
12. [Offline use & internet requirements](#12-offline-use--internet-requirements)
13. [Verified environment, known limitations, future work](#13-verified-environment-known-limitations-future-work)
14. [Licence & attributions](#14-licence--attributions)

Further documents: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (technical architecture) and
[`docs/VIVA_GUIDE.md`](docs/VIVA_GUIDE.md) (viva / evaluation preparation).

---

## 1. Problem statement, motivation, objectives

**Problem.** Edge devices (single-board computers, phones, embedded Linux boxes) have little memory and compute. Post-training
quantization to 8-bit integers is the standard way to shrink a model ≈4× and (sometimes) speed it up — but whether it *helps* depends
on the model, the runtime kernels, the CPU's integer SIMD support, and the calibration data. Engineers need a workbench that answers,
with measurements: *Did it get smaller? Faster? How much accuracy was lost? Which operators were really quantized? Is it deployable?*

**Motivation.** Existing tutorials stop at "run `quantize_dynamic`". They rarely verify that the result executes integer kernels, compare
under equal conditions, report run-to-run noise, or tell you when INT8 is the *wrong* choice.

**Objectives.**

1. Generate genuine INT8 models (dynamic and static PTQ) through the ONNX Runtime quantization API and validate every artifact.
2. Benchmark FP32 vs INT8 with a documented protocol (warm-up, interleaved rounds, monotonic timer, fresh process per run).
3. Evaluate accuracy only against real labels, on identical samples, and say so when it cannot be evaluated.
4. Analyse quantization coverage from the actual graphs, separating *Q/DQ nodes*, *INT8 weights* and *integer kernels*.
5. Recommend a variant deterministically under explicit constraints, with the trade-offs and the strength of the evidence.
6. Persist, compare, re-run and export experiments reproducibly (SQLite + JSON/CSV/PDF/ZIP).

---

## 2. Features

| Area | What it really does |
|---|---|
| **Model Lab** | Upload / register by path / download (explicit, https-only) ONNX files; `onnx.checker`, ONNX Runtime load test, external-data traversal guard; reads inputs/outputs, opset, parameter count, operator histogram, dynamic dims, SHA-256. Optional PyTorch→ONNX conversion for whitelisted torchvision architectures. |
| **Quantization Studio** | `quantize_dynamic` and `quantize_static` from `onnxruntime.quantization`; QDQ or QOperator; U8/S8 types; per-channel; reduce-range; MinMax / Entropy / Percentile calibration with a real `CalibrationDataReader`; operator filter and node exclusion; ORT shape-inference pre-processing; artifact validation (checker, session, I/O parity, inference, finite outputs, FP32-vs-INT8 output deviation). |
| **Benchmark Studio** | Interleaved rounds, rotated variant order, one isolated worker process per (variant, round), optional CPU pinning, median / mean / σ / min / max / P90 / P95 / P99 (only with enough samples), throughput, size, peak RSS, session-init time, run-to-run CV and a noise test; top-1 / top-5 accuracy with Wilson 95 % CI and paired regressions/improvements. |
| **Graph Explorer** | Static graph inspection: operator distribution, Q/DQ structure, eligible operators per method, searchable node table, interactive simplified graph (windowed for large models). |
| **Layer Analysis** | Per-operator status (quantized / folded / excluded / unsupported / skipped), weight dtype, per-channel flag, scale ranges; **runtime kernel profile** parsed from ONNX Runtime's own profiler JSON; integer-kernel evidence from ORT's optimised graph. |
| **Edge Readiness** | Detects OS/CPU/RAM/ISA flags/providers via psutil, OS APIs and ORT; analytical target profiles with a labelled-estimate verdict and checklist; *"not verified on a physical device"* is always shown. |
| **Recommendations** | Deterministic scoring with hard constraints (size, latency, accuracy, memory, provider), evidence gate, noise awareness, trade-offs, evidence level and next experiments. |
| **Experiment History** | SQLite (schema-versioned with migrations): search, filter, sort, open, compare, re-run, export JSON, delete with confirmation (records only). |
| **Reports & Export** | PDF report (native ReportLab charts), CSV (metrics, operators), JSON, ZIP bundle (models only if you select them), quantized model download. |
| **Settings & Diagnostics** | Folders, defaults, limits, disk usage, DB health/backup, orphan-file cleanup, dependency/provider table, actionable environment check. |

---

## 3. Screenshots

Captured from the running application (sample model, Intel Core i7-1185G7 laptop). Re-capture them on your machine after your first run.

| Overview | Benchmark Studio |
|---|---|
| ![Overview](docs/screenshots/overview.jpg) | ![Benchmark results](docs/screenshots/benchmark.jpg) |
| **Quantization Studio** | **Layer Analysis** |
| ![Quantization Studio](docs/screenshots/quantization.jpg) | ![Layer analysis](docs/screenshots/layers.jpg) |

---

## 4. Installation (Windows)

Requirements: Windows 10/11, **Python 3.11 or newer** (3.14.7 verified), ~600 MB free disk for the virtual environment. Internet is needed
**only** for this step.

```bat
cd path\to\automated-int8-profiler
scripts\setup_windows.bat          :: creates .venv and installs the pinned requirements
```

Manual equivalent:

```bat
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt            :: runtime
pip install -r requirements-dev.txt        :: + pytest (for the tests)
```

`requirements.txt` pins the direct dependencies; `requirements-lock.txt` is the complete resolved set that was verified together.
Optional extras (not installed by default): `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` for the
PyTorch conversion feature.

---

## 5. Running, testing, sample workflow

```bat
scripts\run_windows.bat            :: opens http://localhost:8501   (use --no-browser to skip opening a tab)
:: or
.venv\Scripts\python.exe -m streamlit run app.py
```

Run the test-suite (no network, no GPU, no paid services; a tiny CNN is trained locally in a few seconds):

```bat
scripts\run_tests.bat              :: = python -m pytest tests
```

### End-to-end demonstration (≈ 5 minutes on a laptop)

1. **Overview → Load Sample Model.** The first run trains a small CNN on a *synthetic* shapes dataset with NumPy (about 1–3 min depending on your CPU, progress shown) and
   registers it. Nothing is downloaded. (Or run `python scripts/create_demo_model.py` beforehand.)
2. **Model Lab → Inspect.** See inputs `input FLOAT [N,1,28,28]`, 93 704 parameters, 11 nodes, validation status, SHA-256.
3. **Quantization Studio.** Choose *Static* + *QDQ* + calibration *Sample set (synthetic)* → **Quantize model**. Repeat with *Dynamic*, or *QOperator* + *Entropy* + per-channel.
   Each result shows size, time, coverage and the four separate INT8 facts (weights stored, Q/DQ nodes, integer ops in file, integer kernels after ORT optimisation).
4. **Benchmark Studio.** Select all variants, toggle *Evaluate accuracy* (sample set), **Run benchmark experiment**. Inspect the table, run-to-run CV, the noise warnings and the eight charts.
5. **Graph Explorer / Layer Analysis.** Compare the FP32 and quantized graphs; open the runtime kernel profile.
6. **Edge Readiness.** Pick a target profile; read the labelled estimate and the "not verified on hardware" checklist item.
7. **Recommendations.** Set constraints (e.g. *max size 0.2 MB*, *min accuracy 90 %*) and read the ranking, rationale, trade-offs and evidence level.
8. **Reports & Export.** Generate the PDF, download CSV/JSON and the quantized `.onnx`; optionally build a ZIP bundle.
9. **Experiment History.** Re-run or compare experiments; restart the app — everything persists.

> *Example observed during development* (11th-gen Core i7-1185G7, 1 thread, pinned core, sample CNN, 2026-10-23): FP32 ≈ 0.15 ms; static QDQ
> and static QOperator-Entropy ≈ 0.12 ms (≈ 20 % faster); dynamic INT8 ≈ 0.30 ms (≈ 2× **slower**); all INT8 files ≈ 74 % smaller.
> These numbers illustrate that outcomes differ by method and are specific to that machine — measure your own.

---

## 6. System architecture

```
┌─────────────────────────── Streamlit UI (app.py, ui/) ────────────────────────────┐
│ navigation · theme (Stitch tokens) · components · charts · pages/*                 │
└──────────────┬─────────────────────────────────────────────────────────────────────┘
               │ plain dicts / JSON
┌──────────────▼───────────── Services (core/) ──────────────────────────────────────┐
│ model_loader  experiment_manager  quantization_engine  benchmark_engine            │
│ accuracy_evaluator  recommendation_engine  report_generator  artifact_manager      │
│ layer_profiler  hardware_detector  diagnostics  datasets  calibration              │
└──────┬───────────────────────────────────┬─────────────────────────────────────────┘
       │ run_task()  (JSON files, no pickle)│ SQL
┌──────▼─────────────┐              ┌───────▼──────────────┐
│ worker process     │              │ SQLite (database/)   │
│ core/worker.py     │              │ schema v1 + migrations│
│ core/tasks.py      │              └──────────────────────┘
│ onnx / onnxruntime │
└────────────────────┘
```

* **UI process** never loads a user model. It orchestrates and renders stored JSON.
* **Worker processes** (`core/worker.py`) do everything risky or heavy: validation, inspection, quantization, calibration, benchmarking, accuracy evaluation, profiling.
  Requests/results are JSON files; progress uses a line protocol; a wall-clock timeout kills a stuck task; pressing Stop in Streamlit kills the worker.
* **Fresh process per benchmark round** gives attributable memory numbers and prevents one variant benefiting from another's warm caches.
* **SQLite** stores models, quantization attempts, experiments (config snapshot, environment, results, accuracy, warnings, errors, recommendation) and per-variant rows for sorting.

Module map (see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for details):

```
app.py                      entry point (page config, theme, navigation)
config/settings.py          defaults < .env (EDGEQUANT_*) < environment < data/user_settings.json
core/model_inspector.py     static graph metadata, parameter count, op histogram, activation estimate
core/model_validator.py     checker + external-data guard + ORT load test
core/model_loader.py        model library: register/upload/sample, variants, removal
core/model_converter.py     optional torchvision→ONNX (lazy torch import, whitelist)
core/sample_models.py       synthetic shapes dataset + NumPy CNN trainer + ONNX exporter
core/datasets.py            .npz / folder datasets, preprocessing (no pickle)
core/calibration.py         ORT CalibrationDataReader + calibration validation
core/quantization_engine.py dynamic/static quantization, config validation, artifact validation
core/layer_profiler.py      coverage analysis, optimised-graph evidence, ORT profiler parsing, graph layout
core/inference_engine.py    session creation, input shapes/feeds, I/O compatibility
core/benchmark_engine.py    measurement protocol + aggregation
core/accuracy_evaluator.py  top-k accuracy, paired comparison, output deviation
core/memory_profiler.py     peak RSS, CPU pinning / priority
core/recommendation_engine.py deterministic scoring
core/experiment_manager.py  experiment orchestration, compare, re-run
core/report_generator.py    PDF (ReportLab), CSV, JSON, ZIP
core/hardware_detector.py   host facts, target profiles, readiness assessment
core/artifact_manager.py    safe file handling, cleanup, explicit downloads
core/isolation.py, worker.py, tasks.py   subprocess task runner
core/diagnostics.py         environment checks
database/                   schema.sql + repository.py (migrations)
ui/                         theme.css, theme.py, components.py, charts.py, navigation.py, pages/*
utils/                      validation, formatting, metrics, serialization
tests/                      pytest suite
scripts/                    setup/run/test .bat files, create_demo_model.py
```

---

## 7. Quantization theory

**Affine (asymmetric) quantization.** A real value *x* is mapped to an integer *q* with a scale *s* and zero-point *z*:

```
q = clip( round(x / s) + z ,  q_min , q_max )          x̂ = s · (q − z)
```

For `uint8` (q ∈ [0,255]) and an observed range [x_min, x_max] (extended to include 0):
`s = (x_max − x_min) / 255`, `z = round(−x_min / s)`. **Symmetric** quantization fixes `z = 0` (int8) and uses
`s = max(|x_min|, |x_max|) / 127`. Within the representable range the rounding error is at most `s/2`; values outside it are **clipped** (saturation).

**Per-tensor vs per-channel.** Per-tensor uses one (s, z) for the whole weight tensor; per-channel uses one scale per output channel, which
keeps small-range channels precise (usually better accuracy, slightly bigger file).

**Integer arithmetic.** For a layer `y = W·x + b`, ONNX Runtime accumulates `Σ (q_w − z_w)(q_x − z_x)` in **int32**, adds the int32 bias
(scale `s_x·s_w`), and re-quantizes (or dequantizes) with `s_x·s_w / s_y`. Savings: 4× smaller weights, 4× less memory traffic, and — *only if the CPU
has fast integer SIMD (AVX2/AVX-512-VNNI, ARM dot-product) and the kernel is not dominated by (de)quantization overhead* — faster compute.

**Dynamic quantization.** Weights are quantized offline; the scale/zero-point of each *activation* tensor is computed **at run time** from that tensor's
min/max (`DynamicQuantizeLinear`). No calibration data is needed, but every inference pays for the extra reduction + quantize ops — which is why
dynamic quantization of convolutions (`ConvInteger`) is often *slower* than FP32 (this application will show you when that happens). It suits
MatMul/LSTM-heavy models.

**Static quantization & calibration.** Activation ranges are fixed ahead of time by running representative data through the FP32 model:

* **MinMax** — observed min/max (sensitive to outliers).
* **Entropy** — chooses a clipping threshold that minimises the KL divergence between the FP32 and quantized activation histograms.
* **Percentile** — clips at a high percentile (e.g. 99.999 %) to ignore outliers.

Calibration quality depends on the data; this app never invents calibration data.

**Representations.** *QDQ* inserts `QuantizeLinear/DequantizeLinear` pairs around operators; ONNX Runtime fuses them into integer kernels (`QLinearConv`,
`QGemm`, …) when it loads the model. *QOperator* writes the integer operators directly. A Q/DQ node in the file is **not** proof of integer execution —
that is why the app also dumps ONNX Runtime's *optimised* graph and counts integer kernels there.

Reference: B. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018 (arXiv:1712.05877) —
the affine scheme above. ONNX Runtime's quantization documentation describes `quantize_dynamic` / `quantize_static`, QDQ and QOperator formats.

---

## 8. Benchmark methodology & metric formulas

Protocol (also stored with every experiment and printed in the PDF):

1. All artifacts validated; all variants must expose identical input/output signatures.
2. One **fresh worker process per (variant, round)**; rounds interleaved with the variant order **rotated** each round (drift does not favour a variant).
3. In the worker: create the session (timed separately as *session init*), run *warm-up* inferences (discarded), then *iterations* timed with `time.perf_counter_ns()`; GC paused while timing.
4. Identical inputs for all variants: a pool of pre-built batches (fixed-seed synthetic tensor, or real dataset batches) cycled in the same order.
5. **Timed region = `session.run()` only.** It includes ORT's input copy, execution and output materialisation (and any in-graph dynamic-quantization work); it excludes model loading, session initialisation, data loading, pre/post-processing.
6. Optional noise control: pin each worker to one logical CPU and raise its priority one notch (never real-time); applied values are recorded.
7. Peak memory = OS peak working set of the worker (includes the Python + ORT baseline, which is also recorded).

Formulas (all return *undefined*, never 0, on missing/zero inputs):

| Metric | Formula |
|---|---|
| Latency improvement | `(base_ms − new_ms) / base_ms × 100`  (positive = faster, negative = slower) |
| Speed-up factor | `base_ms / new_ms` |
| Throughput | `batch_size / median_latency_seconds` (samples/s) |
| Throughput improvement | `(new_tp − base_tp) / base_tp × 100` |
| Size reduction | `(base_bytes − new_bytes) / base_bytes × 100`  (negative if the model grew) |
| Percentiles | linear interpolation; P90 needs ≥ 10 samples, P95 ≥ 20, P99 ≥ 100, otherwise *n/a* |
| Run-to-run CV | `std(round medians, ddof=1) / mean(round medians)` |
| Within-noise test | `|median_a − median_b| < 2 · max(σ_round_medians_a, σ_round_medians_b)` |
| Top-k accuracy | fraction of samples whose label is among the k highest scores |
| 95 % CI | Wilson score interval on the measured proportion |
| Output deviation | max/mean abs diff, RMSE, cosine similarity, top-1 agreement — labelled *deviation*, **not** accuracy |

Accuracy is computed only for `(N, classes)` score outputs with valid labels; all variants see the same samples in the same order with the same preprocessing.

---

## 9. Recommendation methodology

1. **Evidence gate** — a candidate is ranked only if it completed, has a measured median latency, a known size, ≥ 30 latency samples and ≥ 3 rounds.
2. **Hard constraints** (max size, max median latency, min accuracy, host-RSS budget, preferred provider) are evaluated per candidate and reported as *satisfied / violated / unverified*.
   An unverifiable constraint (e.g. a minimum accuracy without an accuracy measurement) counts as **not satisfied**. Constraints are never folded into the score.
3. **Score** — each available metric is min-max normalised over the valid candidates (1 = best) and combined with priority weights
   (speed 0.6/0.2/0.2, size 0.2/0.6/0.2, accuracy 0.2/0.2/0.6, balanced ⅓ each for speed/size/accuracy). Missing dimensions are dropped and weights re-normalised, with a note.
4. **Outputs** — best overall, fastest, smallest, most accurate, best balanced, best satisfying constraints (only if one exists), each with *why*, supporting measurements,
   constraint status, trade-offs, evidence level (low/medium/high) and *what experiment would raise confidence*.
5. **Noise awareness** — differences inside the run-to-run noise are called out instead of being sold as wins.

---

## 10. Data formats

* **Model**: `.onnx` (external data must stay inside the model's folder).
* **Image archive** `.npz`: `images` (uint8 or float; `(N,H,W)`, `(N,H,W,C)` or `(N,C,H,W)`), optional `labels` (int `(N,)`), optional `class_names`, `description`.
* **Tensor archive** `.npz` (non-image models): one array per model input, keyed by the input name, first axis = samples; optional `labels`.
* **Image folder**: `root/<class_name>/*.png|jpg|jpeg|bmp` (labelled) or a flat folder (calibration only).
* Pickled object arrays are rejected (`allow_pickle=False`).

---

## 11. Security model

Uploaded models and datasets are untrusted. Implemented: extension/size limits, sanitised file names, path-containment checks on every write and delete, ONNX external-data traversal guard,
no pickle anywhere (JSON for IPC, `allow_pickle=False` for NumPy), no shell execution of user data, https-only explicit downloads with host/size confirmation and local/raw-IP hosts blocked,
parsing/inspection/quantization/benchmarking inside worker processes with a time limit, deletion only inside the managed artifacts folder (a model registered *by path* is never deleted),
HTML-escaping of all untrusted text rendered in the UI, localhost-only server, no telemetry.

**Not claimed:** the worker is *crash and time isolation*, **not** a sandbox — it runs with your user's privileges and memory limits are not enforced on Windows.
Treat models from unknown sources accordingly.

---

## 12. Offline use & internet requirements

| Operation | Internet? |
|---|---|
| `pip install` (setup) | **Yes**, once |
| Everything else (quantization, benchmarking, reports, sample model) | No |
| Model Lab → *Download a model* | Yes, only when you confirm a specific https URL |
| PyTorch conversion with pretrained weights | Yes, once (optional) |
| Fonts | Bundled (Geist, JetBrains Mono, SIL OFL) — no web fonts |

The app opens no outbound connections on its own. `AzureExecutionProvider`, which ships in some ONNX Runtime builds and calls a remote service, is deliberately never offered.

---

## 13. Verified environment, known limitations, future work

### Verified environment
Windows 11 Pro, Python 3.14.7, streamlit 1.66.1, onnx 1.23.2, onnxruntime 1.31.0 (CPU), numpy 2.5.4, pandas 3.1.0, plotly 7.1.0, psutil 7.2.2, pillow 13.0.0, reportlab 5.1.0, pytest 9.1.1.
The full automated suite (144 tests) passes in this environment; run `scripts\run_tests.bat` to reproduce.
Other Python versions (3.11–3.13) and Linux/macOS are *expected* to work but were **not verified**.

### Known limitations (honest list)
* **CPU benchmarking only** was verified. No GPU/NPU provider was available; a non-CPU provider is offered only if a session can actually be created with it.
* **Host ≠ edge device.** All latency/memory numbers are from the PC that runs the app. Target profiles are analytical memory budgets; the app always shows *"not verified on a physical device"*.
* The **sample model is tiny** and its dataset is **synthetic**; INT8 gains/losses on real, larger models can differ substantially.
* PyTorch→ONNX **conversion is unverified here** (PyTorch is not installed in the verified environment); the code path is guarded and degrades to an install hint.
* Accuracy is implemented for **single-label classification** `(N, classes)` outputs only. Detection / NLP metrics are not implemented and are reported as unavailable.
* Transformer models, control-flow subgraphs and models > a few hundred MB were **not tested**; control-flow operators are not quantized by ORT's standard path.
* Operator-coverage matching uses node **names**; models with unnamed nodes fall back to operator-type counts (flagged in the UI).
* Non-batch dynamic input dimensions default to 1 (with a warning) because inventing a sequence length would be misleading; override them for realistic timing.
* Worker isolation is not a security sandbox (see §11). CPU pinning uses `psutil.cpu_affinity`, unavailable on macOS.
* ISA features that cannot be queried on the OS (e.g. VNNI on Windows) are reported as *not determinable*, not guessed.

### Future enhancements
Detection/segmentation/NLP metrics; QAT hooks; mixed-precision search guided by layer sensitivity; ARM/Android device runners over SSH for real on-device measurements; TFLite/OpenVINO export; per-layer sensitivity analysis; calibration-set diversity scoring; multi-user history.

---

## 14. Licence & attributions

* Project code: **MIT** (see [`LICENSE`](LICENSE)).
* Fonts bundled in `static/fonts/`: **Geist** (© The Geist Project Authors) and **JetBrains Mono** (© The JetBrains Mono Project Authors), both under the **SIL Open Font License 1.1** — licence texts included.
* UI design: derived from the user-supplied *Stitch* design export (`stitch_edgequant_studio_dashboard_ui`).
* Sample model and datasets: **generated locally** by this project (NumPy; synthetic procedurally rendered shapes). No third-party model or dataset is bundled or downloaded.
* Third-party libraries (Streamlit, ONNX, ONNX Runtime, NumPy, pandas, Plotly, psutil, Pillow, ReportLab, pytest) keep their own licences.
