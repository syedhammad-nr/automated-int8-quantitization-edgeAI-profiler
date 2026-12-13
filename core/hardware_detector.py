"""Host hardware / runtime detection and analytical edge-target profiles.

Detection principle: report only what an API actually told us. Instruction-set capabilities are read
from OS APIs (``IsProcessorFeaturePresent`` on Windows, ``/proc/cpuinfo`` flags on Linux); a
capability that cannot be queried is reported as ``None`` ("not detectable"), never guessed from the
CPU's marketing name.

Target profiles are ANALYTICAL: they describe an assumed memory budget and software environment.
They are not measurements on that hardware.
"""
from __future__ import annotations

import ctypes
import os
import platform
import sys
from typing import Any

# ---------------------------------------------------------------------------------- host ----

def _cpu_model() -> str | None:
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.lower().startswith(("model name", "hardware", "model\t")):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            import subprocess
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=3).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None
    return platform.processor() or None


def _isa_features() -> dict[str, bool | None]:
    """Instruction-set flags that matter for INT8 kernels. ``None`` = could not be determined."""
    feats: dict[str, bool | None] = {"avx2": None, "avx512f": None, "avx512_vnni": None, "avx_vnni": None,
                                     "arm_dotprod": None, "arm_i8mm": None}
    try:
        if sys.platform == "win32":
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            def present(n: int) -> bool:
                return bool(k32.IsProcessorFeaturePresent(n))
            machine = platform.machine().lower()
            if machine in ("amd64", "x86_64", "x86"):
                feats["avx2"] = present(40)
                feats["avx512f"] = present(41)
            elif machine in ("arm64", "aarch64"):
                feats["arm_dotprod"] = present(43)
        elif sys.platform.startswith("linux"):
            flags: set[str] = set()
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.lower().startswith(("flags", "features")):
                        flags |= set(line.split(":", 1)[1].split())
            if flags:
                feats.update({
                    "avx2": "avx2" in flags if "fpu" in flags else None,
                    "avx512f": "avx512f" in flags if "fpu" in flags else None,
                    "avx512_vnni": "avx512_vnni" in flags if "fpu" in flags else None,
                    "avx_vnni": "avx_vnni" in flags if "fpu" in flags else None,
                    "arm_dotprod": ("asimddp" in flags) if "asimd" in flags else None,
                    "arm_i8mm": ("i8mm" in flags) if "asimd" in flags else None,
                })
    except Exception:  # noqa: BLE001
        pass
    return feats


def detect_hardware() -> dict[str, Any]:
    import psutil
    vm = psutil.virtual_memory()
    freq = None
    try:
        f = psutil.cpu_freq()
        freq = round(f.max or f.current) if f else None
    except Exception:  # noqa: BLE001
        pass
    info: dict[str, Any] = {
        "os": platform.system(), "os_release": platform.release(), "os_version": platform.version(),
        "machine": platform.machine(), "cpu_model": _cpu_model(),
        "logical_cpus": psutil.cpu_count(logical=True), "physical_cpus": psutil.cpu_count(logical=False),
        "cpu_max_mhz": freq,
        "ram_total_bytes": int(vm.total), "ram_available_bytes": int(vm.available),
        "python": platform.python_version(), "python_impl": platform.python_implementation(),
        "isa": _isa_features(),
        "gpu_note": ("Accelerators are reported only through ONNX Runtime execution providers; "
                     "no separate GPU probing is performed."),
    }
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
        info["providers"] = list(ort.get_available_providers())
        info["ort_device"] = ort.get_device()
    except Exception as exc:  # noqa: BLE001
        info["onnxruntime"], info["providers"], info["ort_device"] = None, [], None
        info["onnxruntime_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import onnx
        info["onnx"] = onnx.__version__
    except Exception:  # noqa: BLE001
        info["onnx"] = None
    return info


def int8_hardware_note(hw: dict[str, Any]) -> str:
    isa = hw.get("isa", {})
    parts = []
    if isa.get("avx512f"):
        parts.append("AVX-512F present")
    elif isa.get("avx2"):
        parts.append("AVX2 present")
    if isa.get("arm_dotprod"):
        parts.append("ARM dot-product (SDOT/UDOT) present")
    if not parts:
        return "Could not confirm vector-integer instruction support (VNNI/dot-product) on this host."
    note = ", ".join(parts)
    if isa.get("avx512_vnni") is None and isa.get("avx_vnni") is None and hw.get("machine", "").lower() in ("amd64", "x86_64"):
        note += "; VNNI support could not be queried on this OS"
    return note


# ----------------------------------------------------------------------- target profiles ----

TARGET_PROFILES: dict[str, dict[str, Any]] = {
    "generic_cpu": {"label": "Generic CPU", "arch": "any", "ram_mb": 4096,
                    "description": "Any general-purpose CPU with a 4 GB budget (assumption).",
                    "int8_note": "INT8 benefit depends on the CPU's integer SIMD support; verify on target."},
    "x86_64": {"label": "x86-64 CPU", "arch": "x86_64", "ram_mb": 8192,
               "description": "Desktop/laptop/mini-PC class x86-64 with 8 GB budget (assumption).",
               "int8_note": "AVX2/AVX-512 (ideally VNNI) accelerate INT8; U8S8 may saturate without VNNI."},
    "arm_cpu": {"label": "ARM CPU", "arch": "arm64", "ram_mb": 2048,
                "description": "ARM64 single-board-computer class with 2 GB budget (assumption).",
                "int8_note": "ARMv8.2 dot-product instructions speed up INT8; older cores may see little gain."},
    "constrained": {"label": "Memory-constrained edge device", "arch": "any", "ram_mb": 512,
                    "description": "Small embedded Linux device with a 512 MB budget (assumption).",
                    "int8_note": "Full ONNX Runtime may itself be too large; consider a minimal/mobile runtime build."},
    "custom": {"label": "User-defined limits", "arch": "any", "ram_mb": 1024,
               "description": "Your own memory budget.", "int8_note": ""},
}


def assess_edge_readiness(profile: dict[str, Any], *, model_size_bytes: int | None, activation_estimate_bytes: int | None,
                          measured_peak_rss_mb: float | None, measured_rss_increase_mb: float | None,
                          uses_contrib_ops: bool, has_dynamic_inputs: bool, usable_fraction: float,
                          latency_ms: float | None, latency_limit_ms: float | None,
                          physically_tested: bool = False) -> dict[str, Any]:
    """Analytical suitability estimate for a target profile. Every number is labelled measured/estimated."""
    budget_mb = float(profile["ram_mb"]) * float(usable_fraction)
    size_mb = model_size_bytes / 1048576 if model_size_bytes else None
    act_mb = activation_estimate_bytes / 1048576 if activation_estimate_bytes else None
    lower = (size_mb or 0.0) + (act_mb or 0.0) if size_mb is not None else None

    if lower is None:
        verdict, why = "unknown", "Model size is unknown."
    elif lower > budget_mb:
        verdict, why = "does_not_fit", (f"Weights + static activation estimate ({lower:.1f} MB) exceed the usable budget "
                                         f"({budget_mb:.0f} MB).")
    elif measured_peak_rss_mb is not None and measured_peak_rss_mb <= budget_mb:
        verdict, why = "likely_fits", (f"Host-measured peak RSS ({measured_peak_rss_mb:.0f} MB) is within the usable budget "
                                        f"({budget_mb:.0f} MB). Host RSS includes the desktop Python/ONNX Runtime baseline.")
    elif measured_peak_rss_mb is not None:
        verdict, why = "needs_lighter_runtime", (
            f"Host-measured peak RSS ({measured_peak_rss_mb:.0f} MB) exceeds the budget ({budget_mb:.0f} MB), but the "
            f"model itself ({lower:.1f} MB lower bound) fits - a leaner runtime might work.")
    else:
        verdict, why = "likely_fits", (f"Lower-bound estimate ({lower:.1f} MB) fits the usable budget ({budget_mb:.0f} MB); "
                                        "no host RSS measurement available.")

    checklist = [
        {"item": "Model size within memory budget", "status": "pass" if lower is not None and lower <= budget_mb else ("fail" if lower is not None else "unknown"),
         "detail": f"{lower:.1f} MB (weights + activation estimate) vs {budget_mb:.0f} MB usable" if lower is not None else "size unknown", "kind": "estimated"},
        {"item": "Host-measured peak RSS within budget", "status": ("pass" if measured_peak_rss_mb is not None and measured_peak_rss_mb <= budget_mb
                                                                     else "warn" if measured_peak_rss_mb is not None else "unknown"),
         "detail": f"{measured_peak_rss_mb:.0f} MB measured on this host" if measured_peak_rss_mb is not None else "not measured", "kind": "measured (host)"},
        {"item": "Runtime portability", "status": "warn" if uses_contrib_ops else "pass",
         "detail": ("Quantised graph uses com.microsoft contrib operators (e.g. QGemm); the target needs an ONNX Runtime "
                    "build that includes them.") if uses_contrib_ops else "Standard ONNX operators only.", "kind": "static analysis"},
        {"item": "Static input shapes", "status": "warn" if has_dynamic_inputs else "pass",
         "detail": "Dynamic input dimensions must be fixed for deterministic memory/latency." if has_dynamic_inputs else "All input dimensions are static.",
         "kind": "static analysis"},
    ]
    if latency_limit_ms is not None:
        status = "unknown" if latency_ms is None else ("pass" if latency_ms <= latency_limit_ms else "fail")
        checklist.append({"item": "Latency target (host-measured)", "status": status,
                          "detail": (f"{latency_ms:.3f} ms measured on this HOST vs limit {latency_limit_ms:.3f} ms; "
                                     "target-device latency is unverified.") if latency_ms is not None else "no measurement",
                          "kind": "measured (host)"})
    checklist.append({"item": "Physical target-device validation",
                      "status": "pass" if physically_tested else "pending",
                      "detail": "Marked as tested by the user." if physically_tested else
                                "NOT VERIFIED: performance and accuracy on the actual device have not been measured.",
                      "kind": "manual"})
    return {"verdict": verdict, "explanation": why, "budget_mb": budget_mb, "profile_ram_mb": profile["ram_mb"],
            "usable_fraction": usable_fraction, "model_size_mb": size_mb, "activation_estimate_mb": act_mb,
            "lower_bound_mb": lower, "measured_peak_rss_mb": measured_peak_rss_mb,
            "measured_rss_increase_mb": measured_rss_increase_mb, "checklist": checklist,
            "limitations": [
                "Target profiles are analytical assumptions, not hardware measurements.",
                "Activation memory is a static lower-bound estimate (see Model Lab); real usage depends on the runtime's allocator.",
                "Host-measured RSS includes the Python interpreter and full ONNX Runtime, which an embedded deployment may not carry.",
                "Latency measured on this host does not predict latency on the target CPU.",
            ]}


def is_ci_environment() -> bool:
    return bool(os.environ.get("CI"))
