"""Headless Streamlit smoke tests: every page renders without raising, with an empty database and with real data."""
import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

from ui.navigation import PAGE_DEFS
from ui.state import reset_ctx

PAGE_MODULES = [(key, mod) for key, _t, _i, _s, mod in PAGE_DEFS]


def _page_script(module_path: str) -> None:           # executed by AppTest in its own script context
    import importlib
    import sys
    sys.path.insert(0, ".")
    import streamlit as st
    from ui.state import init_state
    from ui.theme import inject_theme
    inject_theme()
    init_state()
    importlib.import_module(module_path).render()


def _run(module_path: str) -> AppTest:
    at = AppTest.from_function(_page_script, args=(module_path,), default_timeout=90)
    at.run()
    return at


@pytest.fixture(autouse=True)
def _fresh_context(home):
    reset_ctx()
    yield
    reset_ctx()


@pytest.mark.parametrize("key,module", PAGE_MODULES)
def test_every_page_renders_on_an_empty_database(key, module):
    at = _run(module)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.markdown) > 0


def test_empty_overview_shows_onboarding_not_numbers():
    at = _run("ui.pages.overview")
    text = " ".join(m.value for m in at.markdown)
    assert "Welcome to EdgeQuant Studio" in text and "pre-filled" in text
    assert "Best latency gain" not in text                      # no KPI strip, hence nothing fabricated
    assert any("Load Sample Model" in b.label for b in at.button)


@pytest.mark.parametrize("key,module", PAGE_MODULES)
def test_every_page_renders_with_real_experiment_data(key, module, home, assets):
    from core.context import AppContext
    from core.isolation import run_task
    from core.quantization_engine import QuantConfig
    ctx = AppContext.create()
    rec, _ = ctx.library.register_path(assets["model"], source="local")
    for cfg in (QuantConfig(method="static", calibration_dataset=str(assets["calib"]), calibration_samples=30), QuantConfig(method="dynamic", weight_type="QUInt8")):
        out = ctx.artifacts.quantized_output_path(rec["name"], cfg.method)
        res = run_task("quantize", {"input_path": rec["file_path"], "output_path": str(out), "config": cfg.to_dict(),
                                    "info_path": str(ctx.artifacts.metadata_path(rec["id"]))}, isolate=False)
        ctx.library.record_quantization(rec, cfg.to_dict(), res.data, None)
    variants = [v["id"] for v in ctx.library.variants_of(rec["id"])]
    ctx.experiments.run_experiment(name="smoke", baseline_id=rec["id"], variant_ids=variants,
                                   config={"rounds": 2, "iterations": 20, "warmup": 2, "profile_runs": 8,
                                           "accuracy": {"enabled": True, "dataset_path": str(assets["eval"])}})
    reset_ctx()
    at = _run(module)
    assert not at.exception, [e.value for e in at.exception]
