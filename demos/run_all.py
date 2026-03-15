"""Run all demos with visual output.

Usage:
    uv run python demos/run_all.py              # default 0.5mm resolution
    uv run python demos/run_all.py --res 0.2    # finer
    uv run python demos/run_all.py --res 1.0    # coarser/faster
"""

import argparse
import shutil
import time
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent / "output"

DEMO_DIRS = ["voxel", "tool", "helix", "coordinates", "simulation", "gcode"]


def clear_output():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    for name in DEMO_DIRS:
        (OUTPUT_DIR / name).mkdir(parents=True, exist_ok=True)
    print(f"Cleared output directory: {OUTPUT_DIR}\n")


def main():
    parser = argparse.ArgumentParser(description="Run all CnC demos")
    parser.add_argument("--res", type=float, default=0.5,
                        help="Voxel resolution in mm (default: 0.5)")
    args = parser.parse_args()

    from demos.demo_voxel import run as run_voxel
    from demos.demo_tool import run as run_tool
    from demos.demo_helix import run as run_helix
    from demos.demo_coordinates import run as run_coordinates
    from demos.demo_simulation import run as run_simulation
    from demos.demo_gcode import run as run_gcode

    t_start = time.perf_counter()
    print(f"Resolution: {args.res} mm\n")

    clear_output()

    demos = [
        ("Voxel",       lambda: run_voxel(resolution=args.res, output_dir=OUTPUT_DIR / "voxel")),
        ("Tool",        lambda: run_tool(resolution=args.res, output_dir=OUTPUT_DIR / "tool")),
        ("Helix",       lambda: run_helix(resolution=args.res, output_dir=OUTPUT_DIR / "helix")),
        ("Coordinates", lambda: run_coordinates(output_dir=OUTPUT_DIR / "coordinates")),
        ("Simulation",  lambda: run_simulation(resolution=args.res, output_dir=OUTPUT_DIR / "simulation")),
        ("G-code",      lambda: run_gcode(resolution=args.res, output_dir=OUTPUT_DIR / "gcode")),
    ]

    for name, fn in demos:
        print(f"=== {name} Demo ===")
        t0 = time.perf_counter()
        fn()
        print(f"  [{time.perf_counter() - t0:.2f}s]")
        print()

    elapsed = time.perf_counter() - t_start
    print(f"=== All demos complete in {elapsed:.1f}s ===")

    # List all output files
    files = sorted(OUTPUT_DIR.rglob("*"))
    files = [f for f in files if f.is_file()]
    print(f"\nGenerated {len(files)} files:")
    for f in files:
        size = f.stat().st_size
        unit = "KB" if size < 1_000_000 else "MB"
        val = size / 1000 if size < 1_000_000 else size / 1_000_000
        print(f"  {f.relative_to(OUTPUT_DIR)}  ({val:.0f} {unit})")


if __name__ == "__main__":
    main()
