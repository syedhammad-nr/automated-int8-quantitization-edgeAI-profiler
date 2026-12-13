"""Report generation: PDF (ReportLab), CSV, JSON and ZIP bundles.

Every number in an export comes from the stored experiment record (SQLite). Charts are drawn with
ReportLab's native chart objects from those same stored values - no external renderer is needed and
nothing is regenerated from different data than the database holds.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any

from config.settings import APP_NAME, APP_SUBTITLE, APP_VERSION, AppSettings
from core.artifact_manager import ArtifactManager
from core.layer_profiler import COVERAGE_METHOD_TEXT
from core.recommendation_engine import Constraints, recommend, candidates_from_experiment
from database.repository import Repository
from utils.formatting import fmt_bytes, fmt_ms, fmt_pct, fmt_ts, now_iso
from utils.serialization import dumps, to_jsonable
from utils.validation import ValidationError

_PDF_REPLACE = {"≤": "<=", "≥": ">=", "—": "-", "–": "-", "·": "|", "Δ": "delta ", "−": "-", "…": "...", "→": "->",
                "µ": "u", "σ": "sigma", "≠": "!=", "±": "+/-", "✓": "ok", "•": "-", "’": "'", "“": '"', "”": '"'}


def pdf_text(value: Any) -> str:
    s = "" if value is None else str(value)
    for k, v in _PDF_REPLACE.items():
        s = s.replace(k, v)
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return s.encode("latin-1", "replace").decode("latin-1")


def _plain(value: Any) -> str:
    """Latin-1 safe text without XML escaping (for table cells that are wrapped in Paragraph separately)."""
    return pdf_text(value)


class ReportGenerator:
    def __init__(self, settings: AppSettings, repo: Repository, artifacts: ArtifactManager):
        self.s, self.repo, self.artifacts = settings, repo, artifacts

    # ----------------------------------------------------------------- assembly ----
    def assemble(self, exp_id: str, constraints: Constraints | None = None) -> dict[str, Any]:
        exp = self.repo.get_experiment(exp_id)
        if not exp:
            raise ValidationError("Experiment not found.")
        if exp["status"] not in ("completed", "incomplete") or not exp.get("results"):
            raise ValidationError(f"Experiment is '{exp['status']}' and has no complete results to report.")
        variants = self.repo.get_experiment_variants(exp_id)
        base = self.repo.get_model(exp["baseline_id"]) if exp.get("baseline_id") else None
        quants = {}
        for v in variants:
            if not v["is_baseline"]:
                q = self.repo.get_quantization_for_variant(v["variant_id"])
                if q:
                    quants[v["variant_id"]] = q
        rec = recommend(candidates_from_experiment(exp["results"], exp.get("accuracy")),
                        constraints or Constraints(priority="balanced"))
        return {"experiment": exp, "variants": variants, "baseline": base, "quantizations": quants,
                "recommendation": rec, "generated_at": now_iso()}

    # --------------------------------------------------------------------- CSV ----
    def metrics_csv(self, exp_id: str) -> str:
        data = self.assemble(exp_id)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["experiment_id", "variant", "is_baseline", "status", "median_ms", "mean_ms", "p95_ms", "throughput_sps",
                    "size_bytes", "size_reduction_pct", "latency_improvement_pct", "top1_accuracy", "peak_rss_mb"])
        for v in data["variants"]:
            w.writerow([exp_id, v["label"], bool(v["is_baseline"]), v["status"], v["median_ms"], v["mean_ms"], v["p95_ms"],
                        v["throughput_sps"], v["size_bytes"], v["size_reduction_pct"], v["latency_improvement_pct"],
                        v["top1"], v["peak_rss_mb"]])
        return buf.getvalue()

    def operators_csv(self, exp_id: str) -> str:
        """Operator-level coverage rows for every quantised variant plus runtime kernels when profiled."""
        data = self.assemble(exp_id)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["variant", "kind", "name", "op_type", "status_or_provider", "detail", "calls", "median_us", "share_pct"])
        from core.model_loader import ModelLibrary  # local import: avoids a cycle at module load
        lib = ModelLibrary(self.s, self.repo, self.artifacts)
        for vid, q in data["quantizations"].items():
            label = next((v["label"] for v in data["variants"] if v["variant_id"] == vid), vid)
            for r in lib.analysis_rows(q["id"]):
                w.writerow([label, "static-graph", r["name"], r["op_type"], r["status"], r.get("quantized_as") or r.get("note", ""),
                            "", "", ""])
        for vid, prof in (data["experiment"]["results"].get("profiles") or {}).items():
            label = next((v["label"] for v in data["variants"] if v["variant_id"] == vid), vid)
            for r in prof.get("kernel_rows", []):
                w.writerow([label, "runtime-kernel", r["kernel"], r["op_type"], r["provider"], "", r["calls"],
                            r["median_us"], r["share_pct"]])
        return buf.getvalue()

    def experiment_json(self, exp_id: str) -> str:
        exp = self.repo.get_experiment(exp_id)
        if not exp:
            raise ValidationError("Experiment not found.")
        exp["variants"] = self.repo.get_experiment_variants(exp_id)
        return dumps(exp, indent=2)

    # --------------------------------------------------------------------- PDF ----
    def build_pdf(self, exp_id: str, out_path: Path | None = None, constraints: Constraints | None = None) -> Path:
        from reportlab.graphics.charts.barcharts import VerticalBarChart
        from reportlab.graphics.shapes import Drawing, String
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

        data = self.assemble(exp_id, constraints)
        exp, variants, base, quants, rec = (data["experiment"], data["variants"], data["baseline"],
                                            data["quantizations"], data["recommendation"])
        results, accuracy, env, cfg = exp["results"], exp.get("accuracy") or {}, exp.get("environment") or {}, exp["config"]
        out = out_path or self.artifacts.report_path(f"report_{exp_id}.pdf")
        out.parent.mkdir(parents=True, exist_ok=True)

        CYAN, VIOLET, EMERALD = colors.HexColor("#0891B2"), colors.HexColor("#7C3AED"), colors.HexColor("#059669")
        INK, MUTED, RULE = colors.HexColor("#0F172A"), colors.HexColor("#475569"), colors.HexColor("#CBD5E1")
        ss = getSampleStyleSheet()
        body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9, leading=12.5, textColor=INK)
        small = ParagraphStyle("small", parent=body, fontSize=7.8, leading=10.5, textColor=MUTED)
        mono = ParagraphStyle("mono", parent=body, fontName="Courier", fontSize=7.6, leading=10)
        h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=INK, spaceAfter=2)
        h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=CYAN,
                            spaceBefore=12, spaceAfter=5, keepWithNext=1)
        h3 = ParagraphStyle("h3", parent=body, fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=INK, spaceBefore=6,
                            keepWithNext=1)
        cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10)
        cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")

        def P(text: Any, style=body) -> Paragraph:
            return Paragraph(pdf_text(text), style)

        def table(rows: list[list[Any]], widths: list[float] | None = None, header: bool = True) -> Table:
            wrapped = [[Paragraph(pdf_text(c), cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
            t = Table(wrapped, colWidths=widths, repeatRows=1 if header else 0)
            st = [("GRID", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                  ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                  ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
            if header:
                st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0F2FE")))
            t.setStyle(TableStyle(st))
            return t

        def short(label: str) -> str:
            low = label.lower()
            if "baseline" in low:
                return "FP32"
            if low.startswith("dynamic"):
                return "Dynamic INT8"
            if low.startswith("static"):
                return "Static " + ("QDQ" if "qdq" in low else "QOp" if "qoperator" in low else "INT8")
            return label[:12]

        def bar_chart(title: str, labels: list[str], values: list[float | None], unit: str, color,
                      vmax: float | None = None) -> Drawing:
            d = Drawing(240 * mm / 2.0 * 1.0, 62 * mm)
            vals = [v if v is not None else 0 for v in values]
            d.add(String(2, 56 * mm, pdf_text(title), fontName="Helvetica-Bold", fontSize=8.5, fillColor=INK))
            ch = VerticalBarChart()
            ch.x, ch.y, ch.width, ch.height = 34, 22, 190 * 0.72, 38 * mm
            ch.data = [vals]
            names, seen_n = [], {}
            for l in labels:
                n0 = short(l)
                seen_n[n0] = seen_n.get(n0, 0) + 1
                names.append(pdf_text(n0 if seen_n[n0] == 1 else f"{n0} #{seen_n[n0]}"))
            ch.categoryAxis.categoryNames = names
            ch.categoryAxis.labels.fontSize = 6.5
            ch.categoryAxis.labels.angle = 0
            ch.categoryAxis.labels.dy = -4
            ch.valueAxis.labels.fontSize = 6.5
            ch.valueAxis.valueMin = 0
            top = max(vals) if vals and max(vals) > 0 else 1
            ch.valueAxis.valueMax = vmax if vmax else top * 1.18
            ch.valueAxis.valueStep = ch.valueAxis.valueMax / 4
            ch.valueAxis.labelTextFormat = "%.3g"
            ch.bars[0].fillColor = color
            ch.bars[0].strokeColor = None
            ch.barLabelFormat = "%.3g"
            ch.barLabels.fontSize = 6.5
            ch.barLabels.nudge = 6
            ch.valueAxis.visibleGrid = True
            ch.valueAxis.gridStrokeColor = RULE
            d.add(ch)
            d.add(String(2, 6, pdf_text(f"Unit: {unit}. Missing values are drawn as 0 and listed as n/a in the table."),
                         fontName="Helvetica", fontSize=6, fillColor=MUTED))
            return d

        story: list[Any] = []
        story.append(P(f"{APP_NAME} - Experiment Report", h1))
        story.append(P(APP_SUBTITLE, small))
        story.append(Spacer(1, 4))
        story.append(table([
            ["Experiment ID", exp["id"], "Status", exp["status"].upper()],
            ["Created", fmt_ts(exp["created_at"]), "Report generated", fmt_ts(data["generated_at"])],
            ["Model", exp.get("model_name") or "-", "Sample run", "YES (synthetic sample model / data)" if exp.get("is_sample") else "no"],
        ], [30 * mm, 55 * mm, 32 * mm, 57 * mm], header=False))

        # -- executive summary
        story.append(P("1. Executive summary", h2))
        ok_vars = [v for v in variants if not v["is_baseline"] and v["status"] == "completed"]
        b = next((v for v in variants if v["is_baseline"]), None)
        lines = [f"This report summarises experiment <b>{pdf_text(exp['id'])}</b> comparing the FP32 baseline "
                 f"<b>{pdf_text(exp.get('model_name'))}</b> with {len(ok_vars)} quantised variant(s). "
                 "All values are measurements stored in the local database."]
        if b and b["median_ms"]:
            for v in ok_vars:
                li, sr = v["latency_improvement_pct"], v["size_reduction_pct"]
                verdict = ("FASTER" if li and li > 0 else "SLOWER") if li is not None else "n/a"
                sentence = (f"- {v['label']}: median latency {fmt_ms(v['median_ms'])} vs {fmt_ms(b['median_ms'])} baseline "
                            f"({fmt_pct(li, 1, True)} latency improvement, i.e. {verdict}); size {fmt_bytes(v['size_bytes'])} "
                            f"({fmt_pct(sr, 1, True)} size reduction)")
                if v["top1"] is not None and b["top1"] is not None:
                    sentence += f"; top-1 {v['top1'] * 100:.2f}% vs {b['top1'] * 100:.2f}% baseline."
                else:
                    sentence += "; accuracy not measured."
                lines.append(pdf_text(sentence))
        lines.append("<b>Recommendation:</b> " + pdf_text(rec.get("summary")))
        for ln in lines:
            story.append(Paragraph(ln, body))
            story.append(Spacer(1, 2))
        story.append(P("INT8 does not always improve speed. Interpret the signs above literally: a negative latency improvement means the "
                       "quantised model was slower than the baseline on this host.", small))

        # -- model metadata
        story.append(P("2. Model metadata", h2))
        if base:
            bi = base["info"]
            story.append(table([
                ["Property", "Value"],
                ["File", base["name"]], ["SHA-256", base["sha256"] or "-"], ["Size", fmt_bytes(base["size_bytes"])],
                ["Opset / IR", f"{bi.get('opset')} / {bi.get('ir_version')}"], ["Producer", bi.get("producer_name") or "unknown"],
                ["Parameters (initialiser elements)", f"{bi.get('parameter_count'):,}" if bi.get("parameter_count") is not None else "-"],
                ["Nodes", bi.get("node_count")],
                ["Inputs", "; ".join(f"{i['name']} {i['dtype']} {i['shape']}" for i in bi.get("inputs", []))],
                ["Outputs", "; ".join(f"{o['name']} {o['dtype']} {o['shape']}" for o in bi.get("outputs", []))],
                ["Operators", ", ".join(f"{k}x{v}" for k, v in list(bi.get("op_histogram", {}).items())[:12])],
            ], [45 * mm, 129 * mm]))
        else:
            story.append(P("Baseline model record is no longer in the database.", body))

        # -- quantization
        story.append(P("3. Quantisation method and configuration", h2))
        if quants:
            for vid, q in quants.items():
                c = q["config"]
                label = next((v["label"] for v in variants if v["variant_id"] == vid), vid)
                res = q.get("result") or {}
                an = res.get("analysis") or {}
                counts = an.get("counts") or {}
                story.append(P(label, h3))
                story.append(table([
                    ["Method", c.get("method")],
                    ["Weight / activation type", f"{c.get('weight_type')} / {c.get('activation_type') if c.get('method') == 'static' else 'n/a (dynamic)'}"],
                    ["Format / calibration", f"{c.get('quant_format') if c.get('method') == 'static' else 'dynamic'} / "
                                             f"{c.get('calibration_method') if c.get('method') == 'static' else 'n/a'}"],
                    ["Per-channel / reduce range", f"{c.get('per_channel')} / {c.get('reduce_range')}"],
                    ["Excluded nodes / op filter", f"{c.get('nodes_to_exclude') or 'none'} / {c.get('op_types_to_quantize') or 'ORT default'}"],
                    ["Quantisation time", f"{(res.get('quantization_seconds') or 0):.2f} s"],
                    ["Size", f"{fmt_bytes(res.get('baseline_size_bytes'))} -> {fmt_bytes(res.get('size_bytes'))} ({fmt_pct(res.get('size_reduction_pct'), 1, True)} reduction)"],
                    ["Operator coverage", f"{counts.get('quantized', '-')} quantised / {an.get('coverage_denominator', '-')} eligible-surviving "
                                          f"= {fmt_pct(an.get('coverage_pct'))}; compute ops {an.get('compute_ops_quantized')}/{an.get('compute_ops_total')}; "
                                          f"{counts.get('folded', 0)} folded, {counts.get('excluded', 0)} excluded, {counts.get('unsupported', 0)} unsupported"],
                    ["Integer kernels (ORT-optimised graph)", ", ".join(f"{k}x{v}" for k, v in (res.get('optimized_graph') or {}).get('integer_kernel_ops', {}).items()) or "none detected"],
                ], [52 * mm, 122 * mm], header=False))
                cal = q.get("calibration")
                if cal:
                    ds = cal.get("dataset", {})
                    story.append(P(f"Calibration dataset: {ds.get('name')} | id {str(ds.get('identifier'))[:16]}... | {cal.get('samples_used')} samples "
                                   f"| batch {cal.get('batch_size')} | synthetic: {ds.get('synthetic')}", small))
            story.append(P("Coverage method: " + COVERAGE_METHOD_TEXT, small))
        else:
            story.append(P("No quantisation records are linked to this experiment's variants.", body))

        # -- comparison
        story.append(P("4. FP32 vs INT8 comparison", h2))
        rows = [["Variant", "Median", "P95", "Throughput", "Size", "Size red.", "Latency impr.", "Top-1", "Peak RSS"]]
        for v in variants:
            rows.append([v["label"], fmt_ms(v["median_ms"]), fmt_ms(v["p95_ms"]) if v["p95_ms"] else "n/a (few samples)",
                         f"{v['throughput_sps']:.1f}/s" if v["throughput_sps"] else "n/a", fmt_bytes(v["size_bytes"]),
                         fmt_pct(v["size_reduction_pct"], 1, True) if not v["is_baseline"] else "-",
                         fmt_pct(v["latency_improvement_pct"], 1, True) if not v["is_baseline"] else "-",
                         f"{v['top1'] * 100:.2f}%" if v["top1"] is not None else "n/a",
                         f"{v['peak_rss_mb']:.0f} MB" if v["peak_rss_mb"] else "n/a"])
        story.append(table(rows, [34 * mm, 17 * mm, 17 * mm, 21 * mm, 17 * mm, 16 * mm, 18 * mm, 14 * mm, 16 * mm]))
        labels = [v["label"] for v in variants]
        charts = [bar_chart("Median latency", labels, [v["median_ms"] for v in variants], "ms (lower is better)", CYAN),
                  bar_chart("Throughput", labels, [v["throughput_sps"] for v in variants], "samples/s (higher is better)", EMERALD),
                  bar_chart("Model size", labels, [(v["size_bytes"] or 0) / 1048576 for v in variants], "MB (lower is better)", VIOLET)]
        if any(v["top1"] is not None for v in variants):
            charts.append(bar_chart("Top-1 accuracy", labels, [(v["top1"] * 100) if v["top1"] is not None else None for v in variants],
                                    "% (higher is better)", colors.HexColor("#D97706"), vmax=100.0))
        story.append(Spacer(1, 4))
        pair_rows = [charts[i:i + 2] for i in range(0, len(charts), 2)]
        for pr in pair_rows:
            story.append(Table([pr + [""] * (2 - len(pr))], colWidths=[87 * mm, 87 * mm]))

        # -- accuracy
        story.append(P("5. Accuracy evaluation", h2))
        if accuracy and accuracy.get("available"):
            ds = accuracy.get("dataset") or {}
            story.append(P(f"Dataset: {ds.get('name')} (id {str(ds.get('identifier'))[:16]}...), {ds.get('n_samples')} samples, "
                           f"{'SYNTHETIC - ' if ds.get('synthetic') else ''}same samples, preprocessing and label mapping used for every variant.", body))
            arows = [["Variant", "Top-1", "95% CI", "Top-5", "Delta vs FP32", "Regressions / improvements", "Samples"]]
            for v in variants:
                a = (accuracy.get("variants") or {}).get(v["variant_id"], {})
                ci = a.get("top1_ci95")
                arows.append([v["label"], f"{a['top1'] * 100:.2f}%" if a.get("top1") is not None else "n/a",
                              f"{ci[0] * 100:.1f}-{ci[1] * 100:.1f}%" if ci and ci[0] is not None else "n/a",
                              f"{a['top5'] * 100:.2f}%" if a.get("top5") is not None else "n/a",
                              f"{a['top1_delta_abs'] * 100:+.2f} pt" if a.get("top1_delta_abs") is not None else "-",
                              f"{a.get('regressions', '-')} / {a.get('improvements', '-')}" if "regressions" in a else "-",
                              a.get("n_evaluated") or "n/a"])
            story.append(table(arows, [38 * mm, 18 * mm, 28 * mm, 16 * mm, 22 * mm, 30 * mm, 18 * mm]))
            story.append(P("Regressions = samples the baseline got right but the variant got wrong; improvements = the reverse.", small))
        else:
            story.append(P("Accuracy is UNAVAILABLE for this experiment: " + pdf_text((accuracy or {}).get("variants", {}).get(exp.get("baseline_id"), {}).get("reason")
                                                                                     or "no labelled dataset was selected."), body))

        # -- methodology
        story.append(P("6. Benchmark methodology", h2))
        for line in results.get("protocol", []):
            story.append(P("- " + line, body))
        bc = results.get("config", {})
        story.append(table([
            ["Provider", bc.get("provider")], ["Threads", bc.get("threads")], ["Graph optimisation", bc.get("graph_opt")],
            ["Batch size", bc.get("batch_size")], ["Warm-up / iterations / rounds", f"{bc.get('warmup')} / {bc.get('iterations')} / {bc.get('rounds')}"],
            ["Input source", json.dumps(bc.get("input_source"))],
        ], [52 * mm, 122 * mm], header=False))

        # -- latency detail
        story.append(P("7. Latency, throughput, size and memory detail", h2))
        drows = [["Variant", "Mean", "Std", "Min", "Max", "P90", "Samples", "Round CV", "Session init", "RSS +"]]
        for vid, v in results["variants"].items():
            lat = v.get("latency") or {}
            drows.append([v["label"], fmt_ms(lat.get("mean_ms")), fmt_ms(lat.get("std_ms")), fmt_ms(lat.get("min_ms")),
                          fmt_ms(lat.get("max_ms")), fmt_ms(lat.get("p90_ms")) if lat.get("p90_ms") else "n/a", lat.get("n", "n/a"),
                          fmt_pct((lat.get("round_cv") or 0) * 100) if lat.get("round_cv") is not None else "n/a",
                          fmt_ms(v.get("session_init_ms")), f"{v['rss_increase_mb']:.1f} MB" if v.get("rss_increase_mb") is not None else "n/a"])
        story.append(table(drows, [32 * mm, 16 * mm, 14 * mm, 16 * mm, 16 * mm, 16 * mm, 14 * mm, 14 * mm, 18 * mm, 14 * mm]))
        story.append(P("Peak memory is the OS-reported peak working set of the worker process on this HOST; 'RSS +' is the increase over the process "
                       "start (Python + ONNX Runtime import baseline excluded).", small))

        # -- recommendation
        story.append(P("8. Recommendation and rationale", h2))
        story.append(P(rec.get("summary") or "", body))
        for n in rec.get("notes", []):
            story.append(P("Note: " + n, small))
        for r in rec.get("recommendations", [])[:4]:
            block = [P(f"{r['headline']}", h3)]
            for w in r["why"]:
                block.append(P("- " + w, body))
            m = r["supporting_metrics"]
            block.append(P(f"Evidence: median {m['median_ms']:.3f} ms, size {m['size_mb']:.2f} MB"
                           + (f", top-1 {m['top1'] * 100:.2f}%" if m.get("top1") is not None else ", accuracy unmeasured")
                           + f". Evidence level: {r['evidence']['level'].upper()} ({'; '.join(r['evidence']['details'])}).", small))
            for t in r["tradeoffs"]:
                block.append(P("Trade-off: " + t, small))
            for cv in r["constraints"]["violated"]:
                block.append(P("CONSTRAINT VIOLATED: " + cv, small))
            for step in r["next_experiments"][:3]:
                block.append(P("Next: " + step, small))
            story.append(KeepTogether(block))
        story.append(P("Scoring method: " + rec.get("method", ""), small))

        # -- limitations
        story.append(P("9. Limitations and warnings", h2))
        limits = list(exp.get("warnings") or []) + [
            "All measurements were taken on the host machine listed below; they are NOT measurements on a physical edge device.",
            "Latency uses the ONNX Runtime CPU provider unless stated; INT8 speed-ups depend on the CPU's integer SIMD support.",
            "Q/DQ nodes in a graph do not by themselves prove integer execution; see the integer-kernel evidence in section 3.",
        ]
        for e in exp.get("errors") or []:
            limits.append("ERROR: " + e)
        for lim in limits:
            story.append(P("- " + str(lim), body))

        # -- environment + reproducibility
        story.append(P("10. Hardware / software environment", h2))
        isa = env.get("isa") or {}
        story.append(table([
            ["OS", f"{env.get('os')} {env.get('os_release')} ({env.get('machine')})"], ["CPU", env.get("cpu_model") or "unknown"],
            ["Cores (physical / logical)", f"{env.get('physical_cpus')} / {env.get('logical_cpus')}"],
            ["RAM total / available at run", f"{fmt_bytes(env.get('ram_total_bytes'))} / {fmt_bytes(env.get('ram_available_bytes'))}"],
            ["Detected ISA flags", ", ".join(f"{k}={v}" for k, v in isa.items() if v is not None) or "none detectable"],
            ["Python / ONNX / ONNX Runtime", f"{env.get('python')} / {env.get('onnx')} / {env.get('onnxruntime')}"],
            ["Execution providers", ", ".join(env.get("providers") or [])],
        ], [52 * mm, 122 * mm], header=False))
        story.append(P("11. Reproducibility", h2))
        story.append(P("To reproduce: register a model with the SHA-256 below, recreate the quantisation configuration(s) from section 3, and run the benchmark "
                       "with the configuration below on comparable hardware. Re-running an experiment from Experiment History re-uses this exact snapshot.", body))
        snap = {k: v for k, v in cfg.items() if k != "variants"}
        story.append(Paragraph(pdf_text(json.dumps(to_jsonable(snap), indent=1)).replace("\n", "<br/>").replace(" ", "&nbsp;"), mono))
        story.append(P("Model SHA-256: " + str(exp.get("model_hash")), mono))
        for v in cfg.get("variants", []):
            story.append(P(f"{v['label']}: sha256 {v.get('sha256')}", mono))
        story.append(P(f"{APP_NAME} v{APP_VERSION}", small))

        def footer(canvas, doc):
            canvas.saveState()
            canvas.setFont("Helvetica", 7)
            canvas.setFillColor(MUTED)
            canvas.drawString(18 * mm, 10 * mm, pdf_text(f"{APP_NAME} | experiment {exp['id']} | measured locally, not on a physical edge device"))
            canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
            canvas.restoreState()

        doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                                bottomMargin=16 * mm, title=f"{APP_NAME} report {exp['id']}", author=APP_NAME)
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        return out

    # ---------------------------------------------------------------------- ZIP ----
    def build_bundle(self, exp_id: str, include_models: list[str] | None = None, include_pdf: bool = True) -> Path:
        """ZIP with report PDF, JSON metadata, CSV metrics/operators and ONLY the models the user selected."""
        out = self.artifacts.report_path(f"bundle_{exp_id}.zip")
        include_models = include_models or []
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            if include_pdf:
                pdf = self.build_pdf(exp_id)
                z.write(pdf, f"report_{exp_id}.pdf")
            z.writestr("experiment.json", self.experiment_json(exp_id))
            z.writestr("benchmark_metrics.csv", self.metrics_csv(exp_id))
            z.writestr("operators.csv", self.operators_csv(exp_id))
            readme = ("EdgeQuant Studio export bundle\n"
                      f"Experiment: {exp_id}\nGenerated: {now_iso()}\n\n"
                      "Contents: report PDF, experiment.json (full stored record), benchmark_metrics.csv, operators.csv"
                      + (", and the model files you selected under models/." if include_models else ".")
                      + "\nOriginal source models and datasets are NOT included unless you selected them.\n")
            z.writestr("README.txt", readme)
            for p in include_models:
                pp = Path(p)
                if pp.is_file():
                    z.write(pp, f"models/{pp.name}")
        return out
