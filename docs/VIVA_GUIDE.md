# Viva / Evaluation Preparation Guide

## 30-second pitch
"EdgeQuant Studio is a local workbench that performs real post-training INT8 quantization with ONNX Runtime, benchmarks FP32 against INT8 under identical,
documented conditions, analyses which operators were truly quantized, and recommends a variant from measured evidence. It never fabricates numbers and says
when INT8 is slower, less accurate or unsuitable."

## What I built vs. what I reused
* **Reused (libraries):** ONNX Runtime's `quantize_dynamic` / `quantize_static` and profiler, ONNX checker/shape inference, Streamlit, Plotly, ReportLab, SQLite.
* **Built:** the measurement protocol, process-isolated workers, calibration-data readers and dataset adapters, artifact validation, evidence-based coverage analysis,
  noise-aware comparison, recommendation engine, experiment store with migrations, PDF/CSV/JSON/ZIP export, hardware/edge analysis, the sample model + synthetic dataset generator
  (NumPy CNN trainer), the UI and the test-suite.

## Key formulas to know
| Topic | Formula |
|---|---|
| Quantize / dequantize | `q = clip(round(x/s)+z)`, `x̂ = s(q−z)` |
| Asymmetric uint8 params | `s=(max−min)/255`, `z=round(−min/s)` |
| Symmetric int8 params | `s=max(|min|,|max|)/127`, `z=0` |
| Max rounding error | `s/2` (inside the range) |
| Integer layer | `int32 acc = Σ(q_w−z_w)(q_x−z_x)`; bias scale `s_x·s_w`; requant scale `s_x·s_w/s_y` |
| Size reduction % | `(base−new)/base×100` (negative ⇒ bigger) |
| Latency improvement % | `(base−new)/base×100` (negative ⇒ slower) |
| Throughput | `batch / median_latency_s` |
| Run-to-run CV | `std(round medians)/mean(round medians)` |
| Within noise | `|Δmedian| < 2·max(σ_a, σ_b)` |
| Wilson 95 % CI | `(p + z²/2n ± z·√(p(1−p)/n + z²/4n²)) / (1+z²/n)`, `z=1.96` |

## Design decisions and the reasoning (likely questions)

**Why a fresh process per benchmark round?** Memory is attributable to one variant, no warmed allocator/caches carry over, a crash/timeout kills only that round, and process-level
variance (core placement, ASLR) shows up in the run-to-run CV instead of hiding.

**Why interleave rounds and rotate order?** Thermal throttling and background load drift over time. If all FP32 rounds ran first, drift would bias the comparison; rotation spreads it across variants.

**Why report the median, not the mean?** Latency distributions are right-skewed (scheduler hiccups). The median is robust; the mean and σ are still stored. P95/P99 appear only with enough samples (≥20/≥100) because a percentile of three numbers is meaningless.

**Why pin to one core / raise priority?** While developing, runs started from the UI (browser busy drawing) showed round-median CVs of 17–42 % without pinning and some bimodal rounds (likely core placement/background load); with pinning plus one priority notch the CVs under the same conditions were 0.6–18 %, and ≈0.2 % when the machine was otherwise idle. It is optional, recorded with the results, and never real-time priority — and it does not remove the need to check the CV.

**What is excluded from the timed region?** Model load, session creation (reported separately), data loading and pre/post-processing. Included: ORT's input copy, execution, output materialisation, and in-graph dynamic-quantization ops.

**Why can INT8 be slower?** (1) Dynamic quantization adds `DynamicQuantizeLinear` reductions each inference; (2) small layers do not amortise (de)quantization; (3) without integer SIMD (VNNI/dot-product) kernels are no faster; (4) signed-int8 activation kernels may be slower than uint8 on x86. The app measured exactly these effects on the sample model (QDQ ≈ 20 % faster, dynamic ≈ 2× slower, QOperator with signed-INT8 activations ≈ 10–25× slower in exploratory runs on the same CPU).

**Dynamic vs static?** Dynamic: no calibration data, activation scales at runtime, good for MatMul/LSTM. Static: calibrated fixed scales, no runtime overhead, needs representative data, best for CNNs. QDQ vs QOperator: QDQ is portable and fused by ORT at load; QOperator hard-codes integer ops.

**How do you know an operator is *really* INT8?** Four separate facts are reported: INT8 weights stored, Q/DQ nodes present, integer operators written in the file, and integer kernels present in ORT's *optimised* graph on this machine. Only the last is evidence of integer execution; Q/DQ nodes alone are not.

**How is operator coverage defined?** `quantized / (eligible − folded)`, where eligible = quantizable operator types (ORT registry ∩ your selection, or confirmed quantized) minus exclusions; Relu/Clip folded into ranges are removed from the denominator; weight-bearing ops have a separate "compute coverage". The UI shows the denominators.

**How is accuracy measured, and when is it refused?** Top-1/top-5 on a labelled dataset, identical samples/preprocessing/order for every variant, Wilson CI, paired regressions/improvements. Refused (shown as unavailable) when there are no labels, the output is not `(N, classes)`, or labels fall outside the class range. Output deviation (max abs diff, cosine…) is shown separately and never called accuracy.

**What does the recommendation engine guarantee?** Deterministic ranking, evidence gate, hard constraints never hidden by the score, unverifiable constraints count as unmet, noise-aware wording, and explicit next experiments. It does *not* assume INT8 is better.

**Why SQLite? Why schema versions?** Zero-install, transactional, single-file persistence that survives restarts; `PRAGMA user_version` + ordered migrations + pre-migration backup make future changes safe.

**Security.** Untrusted files: size/extension limits, sanitised names, path containment, external-data traversal guard, no pickle, no shell, https-only explicit downloads, worker processes with timeouts, HTML-escaped UI text. Honest limit: workers are not a sandbox.

**Why a synthetic sample dataset?** A clean install must run without downloads. Labels are exact by construction, the generator is seeded, and the UI/PDF mark it SYNTHETIC. It demonstrates the pipeline; it is not evidence about real-world accuracy.

## Limitations to state yourself (examiners appreciate it)
Host (PC) measurements ≠ edge-device measurements; CPU provider only verified; classification accuracy only; sample model is tiny/synthetic; PyTorch conversion not verified in the test environment; verified on Windows 11 / Python 3.14.7 only; worker isolation is not a security sandbox; dynamic non-batch dims default to 1.

## Possible exam questions with short answers
1. *What is a zero-point?* The integer that represents real 0; needed so 0 (padding, ReLU) is exact in asymmetric schemes.
2. *Why must the range include 0?* So that zero is exactly representable.
3. *Per-channel vs per-tensor?* One scale per output channel vs one for the tensor; per-channel limits error from channels with small ranges.
4. *What does `reduce_range` do?* Uses 7 bits for weights to avoid saturation in U8S8 kernels on CPUs without VNNI.
5. *What is KL-divergence (entropy) calibration?* Choose the clipping threshold whose quantized histogram is closest to the FP32 histogram.
6. *Why is a bias int32?* Its scale is `s_x·s_w`, matching the int32 accumulator, so it adds without rescaling.
7. *Why can't the app show per-layer timing for every graph node?* ORT fuses nodes and reports kernels of the optimised graph; the UI therefore labels them kernels and never claims a 1:1 mapping.
8. *What if two variants differ by 3 % but run-to-run σ is 10 %?* The within-noise test flags it; claim nothing until more rounds/iterations tighten the estimate.
9. *Is the output of INT8 identical to FP32?* No: rounding and clipping change the numbers; the app shows output deviation and (with labels) the accuracy change.
10. *How would you validate on the real edge device?* Run the same ONNX file with the same protocol on the device (same ORT build/threads), compare to the host numbers, and mark the "physical validation" checklist item.
