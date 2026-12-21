"""Find which model / step of the land-fraction check uses too much memory,
without crashing the notebook kernel.

Each model runs in its own Python process with a memory cap. A model that
exceeds the cap stops with a MemoryError whose traceback names the exact line
that tried to allocate; your kernel is unaffected.

Notebook:
    import diagnose_land_check as dlc
    dlc.main(["CLM", "ORCHIDEE_MICT_CALIPSO"], forcing="ukesm", simulation="hl", cap_gb=3)
    dlc.main(forcing="ukesm", simulation="hl")      # every model in wr.models

Terminal:
    python code/diagnose_land_check.py --forcing ukesm --simulation hl --cap-gb 3 [--models CLM JULES]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import textwrap
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent

# Runs inside the child process. Prints one JSON line per step so the parent
# knows how far it got even if the child is killed.
CHILD = textwrap.dedent(r'''
    import sys, json, resource, time, traceback, faulthandler
    faulthandler.enable()                                   # dump a trace on hard crashes too
    code_dir, model, forcing, simulation, cap_gb = sys.argv[1:6]
    cap = int(float(cap_gb) * 1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))      # allocations beyond this raise MemoryError
    sys.path.insert(0, code_dir)

    def rss_mb():
        try:
            with open("/proc/self/status") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024
        except OSError:
            pass
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    t0 = [time.time()]
    def step(name, **info):
        print(json.dumps({"step": name, "rss_mb": round(rss_mb()),
                          "peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                          "secs": round(time.time() - t0[0], 1), **info}), flush=True)
        t0[0] = time.time()

    try:
        import numpy as np
        import wiemip_io, permafrost_defs as pf
        from wiemip_io import Run
        step("imports")
        run = Run(model, forcing, simulation)
        op, used = None, None
        for var, names in (("soilT", pf.SOILT_NAMES), ("alt", pf.ALT_NAMES),
                           ("tas", ("tas",)), ("cVeg", ("cVeg",))):
            try:
                op = pf.open_variable(run, var, names, registry_fallback=False)
                used = var
                break
            except MemoryError:
                raise                       # never hide running out of memory
            except Exception as e:
                step(f"open {var} skipped", reason=f"{type(e).__name__}: {str(e)[:150]}")
        if op is None:
            raise RuntimeError("no grid variable could be opened directly")
        step(f"open_variable({used})", dims=dict(op.da.sizes), notes=op.notes)
        grid = op.da.isel(time=0)
        if op.level_dim:
            grid = grid.isel({op.level_dim: 0})
        grid = grid.load()
        step("read one 2-D slice")
        ad = wiemip_io._adapter_for(model)
        path = None
        if ad is not None:
            try:
                path = str(ad.area_weight_path)
            except MemoryError:
                raise                       # never hide running out of memory
            except Exception as e:
                path = f"ERROR {type(e).__name__}"
        step("adapter.area_weight_path", path=path)
        w = wiemip_io.land_weights(model, forcing, simulation, grid)
        step("land_weights", source=w.source, notes=list(w.notes))
        total = float(np.nansum(w.land_area_m2.values))
        step("done", land_area_m2=f"{total:.4e}")
    except MemoryError:
        print(json.dumps({"step": "MEMORY CAP HIT", "traceback": traceback.format_exc()}), flush=True)
        sys.exit(3)
    except Exception as e:
        print(json.dumps({"step": "ERROR", "error": f"{type(e).__name__}: {e}",
                          "traceback": traceback.format_exc()}), flush=True)
        sys.exit(2)
''')


def run_model(model: str, forcing: str, simulation: str, cap_gb: float, timeout_s: int) -> dict:
    cmd = [sys.executable, "-c", CHILD, str(CODE_DIR), model, forcing, simulation, str(cap_gb)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        out, err, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err, code = f"timed out after {timeout_s} s", "timeout"
    steps = []
    for line in out.splitlines():
        try:
            steps.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return {"model": model, "exit": code, "steps": steps, "stderr": err.strip()[-2000:]}


def report(r: dict) -> dict:
    steps = r["steps"]
    last = steps[-1] if steps else {}
    peak = max((s.get("peak_mb", 0) for s in steps), default=0)
    status = {0: "ok", 2: "error", 3: "MEMORY CAP HIT", "timeout": "TIMEOUT"}.get(
        r["exit"], f"killed (exit {r['exit']})")
    print(f"\n=== {r['model']}: {status}   peak {peak} MB")
    for s in steps:
        extra = {k: v for k, v in s.items() if k not in ("step", "rss_mb", "peak_mb", "secs", "traceback")}
        print(f"  {s['step']:<32s} rss {s.get('rss_mb', ''):>6} MB  peak {s.get('peak_mb', ''):>6} MB  "
              f"{s.get('secs', ''):>6} s  {json.dumps(extra)[:220] if extra else ''}")
        if "traceback" in s:
            tb = s["traceback"].rstrip().splitlines()
            ours = []                                  # frames in this repo's code/ folder
            for i, line in enumerate(tb):
                if line.strip().startswith('File "') and str(CODE_DIR) in line:
                    ours.append(line.strip())
                    if i + 1 < len(tb):
                        ours.append("    " + tb[i + 1].strip())
            print("      where in code/ (innermost last):")
            print(textwrap.indent("\n".join(ours) or "(no frame in code/)", "        "))
            print("      error: " + tb[-1].strip())
    if r["exit"] not in (0, 2, 3) and r["stderr"]:
        print("  stderr (last lines):")
        print(textwrap.indent(r["stderr"][-1500:], "      "))
    return {"model": r["model"], "status": status, "peak_MB": peak,
            "last_step": last.get("step", "(none)")}


def main(models=None, forcing="ukesm", simulation="hl", cap_gb: float = 3.0, timeout_s: int = 900):
    """Run the land check per model in a capped subprocess; return a summary DataFrame."""
    import pandas as pd

    if models is None:
        sys.path.insert(0, str(CODE_DIR))
        import wiemip_registry as wr

        models = [str(m) for m in wr.models]
    rows = [report(run_model(m, forcing, simulation, cap_gb, timeout_s)) for m in models]
    df = pd.DataFrame(rows)
    print("\nSummary:")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Per-model memory diagnosis of the land check.")
    p.add_argument("--forcing", default="ukesm")
    p.add_argument("--simulation", default="hl")
    p.add_argument("--models", nargs="*")
    p.add_argument("--cap-gb", type=float, default=3.0)
    p.add_argument("--timeout", type=int, default=900)
    a = p.parse_args()
    main(a.models, a.forcing, a.simulation, a.cap_gb, a.timeout)
