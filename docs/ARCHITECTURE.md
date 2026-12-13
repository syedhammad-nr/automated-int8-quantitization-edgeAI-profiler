# EdgeQuant Studio — Technical Architecture

## 1. Design principles

1. **Measure, never simulate.** Every metric originates from an ONNX file or an ONNX Runtime execution. No random/placeholder numbers; missing = `None` = rendered as `—`/`n/a`.
2. **Separate the UI from the risky work.** The Streamlit process only orchestrates and renders. Anything that parses, loads or runs an untrusted model happens in a worker process.
3. **Reproducibility.** Each experiment stores a configuration snapshot, the environment (CPU, ISA flags, versions), file hashes, seeds and the measurement protocol.
4. **Honest labelling.** Estimates are labelled estimates; host measurements are labelled host; synthetic data is labelled synthetic; sample runs are labelled samples.
5. **Offline-first.** No network calls unless the user explicitly starts a download/conversion; fonts are bundled.

## 2. Layers

| Layer | Package | Responsibility |
|---|---|---|
| Presentation | `ui/`, `app.py` | Navigation, Stitch-derived theme, reusable components, Plotly charts, one module per page |
| Application services | `core/` | Model library, quantization, benchmarking, accuracy, recommendations, reports, experiments |
| Isolation | `core/isolation.py`, `core/worker.py`, `core/tasks.py` | Run named tasks in a subprocess (JSON in/out, progress protocol, timeout, kill-on-stop) |
| Persistence | `database/` | SQLite schema, versioned migrations, repository |
| Utilities | `utils/` | Validation/path safety, formatting, metric formulas, strict-JSON serialization |
| Configuration | `config/settings.py` | Defaults < `.env` (`EDGEQUANT_*` only) < environment < `data/user_settings.json` |

`core.context.AppContext` wires settings → repository → artifact manager → model library → experiment manager. Streamlit caches one instance (`st.cache_resource`).

## 3. Task isolation protocol

```
parent                                   worker (python core/worker.py req.json res.json)
  write request.json {task, params}  ─▶   read request, import core.tasks.TASKS[task]
  Popen(stdout=PIPE, stderr=file)         task(params, progress)  →  prints "@@PROGRESS {f, m}" lines
  read stdout lines → on_progress()       write result.json {ok, data | error{type,message,traceback}}
  Timer(timeout) → kill()
  finally: kill if still running; delete the temp folder
```

* No pickle. Large inputs (full model metadata) are passed as file paths.
* Tasks: `inspect_model`, `quantize`, `benchmark_round`, `evaluate_accuracy`, `profile_runtime`, `optimized_graph`, `provider_probe`, `validate_dataset`, `make_samples`, `convert_pytorch`, `ping`.
* `EDGEQUANT_ISOLATE_WORKERS=0` runs tasks in-process (used by most unit tests for speed; dedicated tests exercise the real subprocess, timeout and crash paths).
* The worker is **not** a sandbox: it provides crash containment, wall-clock limits and clean memory attribution only.

## 4. Quantization pipeline (`core/quantization_engine.py`)

1. `validate_config(cfg, model_info)` — method/type/format checks, operator support from ONNX Runtime's registries (`IntegerOpsRegistry`, `QLinearOpsRegistry`, `QDQRegistry`), excluded-node existence, already-quantized models rejected, warnings for known pitfalls (dynamic Conv, QOperator+INT8 activations, per-channel with old opsets).
2. Static only: open the user dataset, check shape/dtype against the model input, optional `quant_pre_process(skip_optimization=True)`, build a lazy `CalibrationDataReader`.
3. Call `quantize_static` / `quantize_dynamic`. Failure ⇒ raise with the real error; partial output deleted; original untouched.
4. **Artifact validation**: `onnx.checker`, ORT session, I/O-signature parity with FP32, inference on probe data, finite outputs, FP32-vs-INT8 output deviation.
5. **Coverage analysis** (`core/layer_profiler.analyze_quantization`) and **optimised-graph evidence** (ORT writes its optimised graph; integer kernels are counted there).
6. Result stored: `quantizations` row (config, calibration summary, result JSON) + `models` row for the variant + a sidecar JSON with per-node rows.

### Coverage definition
```
eligible  = baseline nodes whose type is quantizable under the config (registry ∩ user filter) OR confirmed quantized in the output, minus user exclusions
quantized = eligible nodes rewritten in the file: Q/DQ-wrapped (QDQ) | replaced by <name>_quant integer op (QOperator/dynamic) | operating on int8/uint8 tensors
folded    = Relu/Clip removed because the quantization range reproduces them
coverage% = quantized / (eligible − folded)
compute coverage = same ratio over Conv/ConvTranspose/MatMul/Gemm/Attention/LSTM/GRU
graph share = (quantized + folded) / all baseline nodes
```
Matching is evidence-first (what the output file actually contains). Unnamed nodes cannot be matched individually; the report falls back to operator-type counts and says so.

## 5. Benchmark & accuracy pipeline

* `benchmark_engine.run_benchmark` loops `rounds × variants` (rotating order) and calls `run_task("benchmark_round")`; the worker builds the shared input pool, warms up, times `session.run`, samples peak RSS, and returns raw per-iteration latencies.
* Aggregation uses `utils.metrics` (median/mean/std/min/max/P90/P95/P99 with minimum-sample rules, round medians, CV, noise test).
* `accuracy_evaluator.evaluate_variants` evaluates each variant in its own worker on the same samples, saves logits to temporary `.npy` files (never kept in memory in the UI), then computes paired statistics (delta, regressions/improvements, Wilson CI, output deviation) and deletes the temp tensors.
* `experiment_manager.run_experiment` is the single orchestration point; it persists `running` first, and ends as `completed` only when every variant produced every round; otherwise `incomplete`/`failed` (kept for diagnostics, never stored as zero-latency).

## 6. Database (SQLite)

Tables: `models`, `quantizations`, `experiments`, `experiment_variants`, `settings`. `PRAGMA user_version` is the schema version; `database/repository.py` holds an ordered `MIGRATIONS` list (v1 = `schema.sql`) and copies the file to `<db>.bak-v<N>` before migrating an existing database. A database newer than the application is refused. WAL mode, foreign keys on, one short-lived connection per operation. JSON columns are strict JSON (`NaN/Inf → null`). Deleting a record never deletes a file; file deletion is a separate, explicit, path-checked call that only touches the managed artifacts folder.

## 7. UI architecture

* `st.navigation(position="hidden")` + a custom sidebar (`ui/navigation.py`) with brand, active-model card, grouped `st.page_link`s and a runtime footer; pages are modules exposing `render()`.
* `ui/theme.css` re-expresses the Stitch export's tokens as CSS variables (surfaces `#0a0e16/#181c24/#1c2028`, cyan `#06b6d4`, violet `#8b5cf6`, emerald, amber, coral; Geist + JetBrains Mono; radii 2/4/8/12 px; 8-pt spacing) and restyles Streamlit widgets. If the CSS is missing the app still works with Streamlit's dark theme.
* `ui/components.py` builds HTML fragments (cards, KPI tiles, pills, tables, notices, check items) with **HTML-escaping by default** (`Raw` marks trusted markup).
* Charts: colour follows the entity (baseline = slate; variants take cyan, violet, emerald, amber in stable order); status colours are reserved for sign/status; every chart has a legend, selective direct labelling, hover tooltips and a table view.

## 8. Testing strategy

`tests/` (pytest): metric formulas, model inspection/validation (including malformed files and external-data traversal), dynamic and static quantization (QDQ, QOperator, per-channel, entropy/percentile, exclusions, failure handling), calibration reader, benchmark aggregation and failure semantics, subprocess worker/timeout, accuracy computation verified against an independent NumPy/ORT recomputation, database persistence/migration/queries, recommendation constraints, security (paths, names, URLs, pickles, limits, deletion rules), exports agreeing with the DB, PDF content, ZIP contents, diagnostics, and headless Streamlit smoke tests for every page with empty and populated databases. A tiny CNN is trained from scratch in the session fixture, so nothing is downloaded.
