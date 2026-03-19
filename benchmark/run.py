"""CLI entry point for running benchmarks.

Usage:
    uv run python benchmark/run.py                      # helix (built-in)
    uv run python benchmark/run.py --stl model.stl       # from STL
    uv run python benchmark/run.py --res 0.5 --angles 8  # finer, more angles
"""

import argparse
import time

import numpy as np

from cnc.tool.geometry import VBit, BallNose, Tool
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
    parser.add_argument("--stepover", type=float, default=0.5,
                        help="Y stepover between rows (mm)")
    parser.add_argument("--diameter", type=float, default=35.0,
                        help="Stock diameter (mm)")
    parser.add_argument("--length", type=float, default=35.0,
                        help="Stock length (mm)")
    parser.add_argument("--tool", choices=["vbit", "ballnose"], default="vbit")
    parser.add_argument("--feedrate", type=float, default=600.0,
                        help="Cutting feedrate (mm/min), max ~600 for Snapmaker")
    parser.add_argument("--y-step", type=float, default=None,
                        help="Y step between scanline positions (mm)")
    parser.add_argument("--safety", type=float, default=None,
                        help="Safety margin multiplier (× resolution)")
    parser.add_argument("--angles", type=int, default=2,
                        help="Number of A-axis angles (evenly spaced, default 2=opposing)")
    parser.add_argument("--continuous", action="store_true",
                        help="Use continuous 4-axis mode (A rotates during Y sweeps)")
    parser.add_argument("--waterline", action="store_true",
                        help="Use Z-level waterline mode (lathe-style ring cuts)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output folder for animations (default: benchmark/output/<timestamp>)")
    args = parser.parse_args()

    stock_radius = args.diameter / 2.0

    # Tool
    if args.tool == "vbit":
        cutter = VBit(angle_deg=20.0, tip_radius=0.15, flute_length=24.0,
                       max_radius=3.175 / 2)
        tool = Tool(cutter,
                    stage1_radius=cutter.max_radius,  # 1.6mm (bit radius)
                    stage1_length=3.0,
                    stage2_radius=3.0,
                    stage2_length=3.0)
        tool_name = "20deg V-bit (0.3mm tip)"
    else:
        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter,
                    stage1_radius=2.0,
                    stage1_length=3.0,
                    stage2_radius=3.0,
                    stage2_length=3.0)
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
        output_dir = Path(f"benchmark/output/{ts}_{tool_tag}_{args.res}mm")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Output: {output_dir}")
    print()

    # Angles
    # Opposing pair ordering: alternates between an angle and its opposite.
    # [90,270,0,180] instead of [90,180,270,0] — better heightmap interleaving.
    base_angles = [90.0 + i * 360.0 / args.angles for i in range(args.angles)]
    if args.angles == 4:
        angle_list = [base_angles[0], base_angles[2], base_angles[1], base_angles[3]]
    elif args.angles == 2:
        angle_list = base_angles
    else:
        angle_list = base_angles
    print(f"  Angles: {angle_list}")

    # Run benchmark
    result = run_benchmark(
        reference=reference,
        stock_radius=stock_radius,
        tool=tool,
        stepover=args.stepover,
        feedrate=args.feedrate,
        output_dir=output_dir,
        angles=angle_list,
        continuous=args.continuous,
        waterline=getattr(args, 'waterline', False),
        y_step=args.y_step,
        safety_margin=args.safety,
    )

    elapsed = time.perf_counter() - t0
    score = result['score']
    program = result['program']
    combined = result['combined']

    print(f"  G-code: {len(program.moves)} moves, "
          f"{program.cutting_moves} cutting")
    print_score(score, label="Results", combined=combined, program=program)
    print(f"\n  Wall time: {elapsed:.1f}s")

    # Save results text file
    _pf = lambda v: "PASS" if v else "FAIL"
    total_secs = program.duration_seconds()
    mins, secs = divmod(int(total_secs), 60)
    acc_s = combined.get('accuracy', 0)
    mat_s = combined.get('material_removed', 0)
    mrr_s = combined.get('mrr', 0)
    eff_s = combined.get('efficiency', 0)
    results_text = (
        f"=== Benchmark Results ===\n"
        f"Shape: {shape_name}\n"
        f"Resolution: {args.res}mm\n"
        f"Stock: {args.diameter}mm dia x {args.length}mm cylinder\n"
        f"Tool: {tool_name}\n"
        f"Stepover: {args.stepover}mm\n"
        f"Angles: {angle_list}\n"
        f"\n"
        f"PASS/FAIL:\n"
        f"  Collision-free:  {_pf(combined['collision_free'])}\n"
        f"  Zero overcut:    {_pf(combined['overcut_free'])}\n"
        f"  X-ordered:       {_pf(combined['x_ordered'])}\n"
        f"\n"
        f"G-code: {len(program.moves)} moves, {program.cutting_moves} cutting\n"
        f"\n"
        f"Carving:\n"
        f"  Overcut:   {score['overcut_count']:,} voxels ({score['overcut_volume_mm3']:.1f} mm3)\n"
        f"  Undercut:  {score['undercut_count']:,} voxels ({score['undercut_volume_mm3']:.1f} mm3)\n"
        f"  Accuracy:  {combined.get('accuracy_raw', score['accuracy'])*100:.1f}%\n"
        f"\n"
        f"Score breakdown (weights: accuracy={combined.get('weights',{}).get('accuracy',70)}, "
        f"material={combined.get('weights',{}).get('material_removed',15)}, "
        f"mrr={combined.get('weights',{}).get('mrr',10)}, "
        f"efficiency={combined.get('weights',{}).get('efficiency',5)}):\n"
        f"  Accuracy:    {acc_s*100:5.1f}% -> {combined.get('weights',{}).get('accuracy',70)*acc_s:5.1f}/{combined.get('weights',{}).get('accuracy',70)}"
        f"  (raw {combined.get('accuracy_raw', 0)*100:.1f}%, log-scaled)\n"
        f"  Material:    {mat_s*100:5.1f}% -> {combined.get('weights',{}).get('material_removed',15)*mat_s:5.1f}/{combined.get('weights',{}).get('material_removed',15)}"
        f"  (undercut {score['undercut_count']:,})\n"
        f"  MRR:         {mrr_s*100:5.1f}% -> {combined.get('weights',{}).get('mrr',10)*mrr_s:5.1f}/{combined.get('weights',{}).get('mrr',10)}"
        f"  ({combined.get('mrr_raw', 0):.1f}/{combined.get('target_mrr', 0):.0f} mm3/s)\n"
        f"  Efficiency:  {eff_s*100:5.1f}% -> {combined.get('weights',{}).get('efficiency',5)*eff_s:5.1f}/{combined.get('weights',{}).get('efficiency',5)}\n"
        f"\n"
        f"Motion:\n"
        f"  Cutting distance:  {program.cutting_distance:,.1f} mm\n"
        f"  Rapid distance:    {program.rapid_distance:,.1f} mm\n"
        f"  Efficiency:        {combined['efficiency']*100:.1f}%\n"
        f"  Estimated time:    {mins}m {secs:02d}s\n"
        f"  MRR:               {combined.get('mrr_raw', 0):.2f} mm3/s"
        f" (target: {combined.get('target_mrr', 0):.2f})\n"
        f"\n"
        f"Combined score:  {combined['combined_score']:.1f} / 100\n"
        f"\n"
        f"Wall time: {elapsed:.1f}s\n"
    )
    with open(output_dir / 'results.txt', 'w') as f:
        f.write(results_text)
    print(f"  -> {output_dir / 'results.txt'}")


if __name__ == '__main__':
    main()
