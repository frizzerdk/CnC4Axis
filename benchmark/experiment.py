"""Quick experiment runner — test toolpath variations without rendering."""

import sys
import time

from benchmark.runner import run_benchmark
from benchmark.voxelize import make_helix_reference
from cnc.tool.geometry import VBit, Tool


def make_env():
    ref = make_helix_reference(resolution=0.3, stock_length=35.0, stock_diameter=35.0)
    cutter = VBit(angle_deg=20.0, tip_radius=0.15, flute_length=24.0, max_radius=3.175/2)
    tool = Tool(cutter, stage1_radius=cutter.max_radius, stage1_length=3.0,
                stage2_radius=3.0, stage2_length=3.0)
    return ref, tool


def run_exp(label, ref, tool, **kwargs):
    """Run one experiment and print results."""
    defaults = dict(stock_radius=17.5, stepover=0.15, feedrate=600)
    defaults.update(kwargs)
    t0 = time.perf_counter()
    try:
        result = run_benchmark(reference=ref, tool=tool, **defaults)
    except Exception as e:
        print(f"{label:40s} | ERROR: {e}")
        return None
    dt = time.perf_counter() - t0
    s = result['event_summary']
    c = result['combined']
    sc = result['score']
    p = result['program']
    ev = s['total_events']
    oc = sc['overcut_count']
    ok = "OK" if ev == 0 and oc == 0 else "FAIL"
    print(f"{label:40s} | {ok:4s} ev={ev:4d} oc={oc:3d} uc={sc['undercut_count']:5d} "
          f"acc={sc['accuracy']*100:5.1f} mrr={c['mrr_raw']:5.2f} "
          f"eff={c['efficiency']*100:4.1f} score={c['combined_score']:5.1f} "
          f"cut={p.cutting_distance/1000:5.1f}km {dt:.0f}s",
          flush=True)
    return result


if __name__ == '__main__':
    ref, tool = make_env()
    print(f"{'Experiment':40s} | {'':4s} {'ev':>4s} {'oc':>3s} {'uc':>5s} "
          f"{'acc':>5s} {'mrr':>5s} {'eff':>4s} {'score':>5s} {'cut':>8s}")
    print("-" * 120)

    # Baseline
    run_exp("baseline", ref, tool)
