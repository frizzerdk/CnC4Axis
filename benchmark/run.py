"""CLI entry point for running benchmarks.

Usage:
    uv run python benchmark/run.py                      # helix (built-in)
    uv run python benchmark/run.py --stl model.stl       # from STL
    uv run python benchmark/run.py --res 0.5 --angles 8  # finer, more angles
"""

import argparse
import time

import numpy as np

from cnc.tool.geometry import VBit, BallNose
from cnc.machine.config import SNAPMAKER_ARTISAN

from benchmark.voxelize import load_reference, make_helix_reference
from benchmark.runner import run_benchmark
from benchmark.score import print_score


def main():
    parser = argparse.ArgumentParser(description="Benchmark toolpath algorithm")
    parser.add_argument("--stl", type=str, default=None,
                        help="Path to STL file (default: built-in helix)")
    parser.add_argument("--res", type=float, default=1.0,
                        help="Voxel resolution in mm")
    parser.add_argument("--angles", type=int, default=4,
                        help="Number of indexed angles (default 4)")
    parser.add_argument("--stepover", type=float, default=0.5,
                        help="Y stepover between rows (mm)")
    parser.add_argument("--diameter", type=float, default=35.0,
                        help="Stock diameter (mm)")
    parser.add_argument("--length", type=float, default=70.0,
                        help="Stock length (mm)")
    parser.add_argument("--tool", choices=["vbit", "ballnose"], default="vbit")
    parser.add_argument("--output", type=str, default=None,
                        help="Output folder for animations (default: benchmark/output/<timestamp>)")
    args = parser.parse_args()

    stock_radius = args.diameter / 2.0
    angle_list = [i * 360.0 / args.angles for i in range(args.angles)]

    # Tool
    if args.tool == "vbit":
        tool = VBit(angle_deg=20.0, tip_radius=0.15, flute_length=24.0,
                     max_radius=3.175 / 2)
        tool_name = "20deg V-bit (0.3mm tip)"
    else:
        tool = BallNose(radius=2.0, flute_length=8.0)
        tool_name = "Ball-nose (r=2mm)"

    # Reference shape
    print("=== Benchmark ===")
    t0 = time.perf_counter()

    if args.stl:
        print(f"  Loading: {args.stl}")
        reference = load_reference(args.stl, args.length, args.diameter, args.res)
        shape_name = args.stl
    else:
        print("  Shape: DNA helix (built-in)")
        reference = make_helix_reference(args.res, args.length, args.diameter)
        shape_name = "DNA helix"

    print(f"  Reference: {reference.count_material():,} voxels")
    print(f"  Stock: {args.diameter}mm dia x {args.length}mm cylinder")
    print(f"  Tool: {tool_name}")
    print(f"  Angles: {angle_list}")
    print(f"  Resolution: {args.res}mm, stepover: {args.stepover}mm")
    print()

    # Output directory
    if args.output:
        from pathlib import Path
        output_dir = Path(args.output)
    else:
        from pathlib import Path
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tool_tag = args.tool
        output_dir = Path(f"benchmark/output/{ts}_{tool_tag}_{args.angles}ang_{args.res}mm")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Output: {output_dir}")
    print()

    # Run benchmark
    result = run_benchmark(
        reference=reference,
        stock_radius=stock_radius,
        tool=tool,
        angles=angle_list,
        stepover=args.stepover,
        output_dir=output_dir,
    )

    elapsed = time.perf_counter() - t0
    score = result['score']
    program = result['program']

    print(f"  G-code: {len(program.moves)} moves, "
          f"{program.cutting_moves} cutting")
    print_score(score, label="Results")
    print(f"\n  Time: {elapsed:.1f}s")


if __name__ == '__main__':
    main()
