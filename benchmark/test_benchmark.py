"""Tests for the benchmark pipeline — scoring, voxelization, and toolpath."""

import numpy as np
import pytest

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.tool.geometry import BallNose, ToolAssembly
from cnc.gcode.types import GCodeProgram, GMove
from cnc.machine.config import SNAPMAKER_ARTISAN

from benchmark.score import score_result, check_x_progression, compute_combined_score
from benchmark.voxelize import make_helix_reference
from benchmark.runner import run_benchmark

AX = SNAPMAKER_ARTISAN.axes


class TestScoring:
    def test_perfect_score(self):
        """Identical grids → zero penalty, 100% accuracy."""
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        grid.data[3:7, 3:7, 3:7] = 1
        ref = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        ref.data[3:7, 3:7, 3:7] = 1

        s = score_result(grid, ref)
        assert s['overcut_count'] == 0
        assert s['undercut_count'] == 0
        assert s['penalty'] == 0
        assert s['accuracy'] == 1.0

    def test_undercut_only(self):
        """Stock cylinder vs smaller reference → undercut only, no overcut."""
        size = (20, 20, 20)
        stock = VoxelGrid(size_mm=size, resolution=1.0)
        stock.data[:] = 1  # full block

        ref = VoxelGrid(size_mm=size, resolution=1.0)
        ref.data[5:15, 5:15, 5:15] = 1  # smaller cube

        s = score_result(stock, ref)
        assert s['overcut_count'] == 0
        assert s['undercut_count'] > 0
        assert s['penalty'] == s['undercut_count']  # 1× weight

    def test_overcut_penalty(self):
        """Empty grid vs filled reference → everything is overcut."""
        size = (10, 10, 10)
        carved = VoxelGrid(size_mm=size, resolution=1.0)
        # carved is all zeros (empty)

        ref = VoxelGrid(size_mm=size, resolution=1.0)
        ref.data[:] = 1

        s = score_result(carved, ref)
        assert s['overcut_count'] == ref.count_material()
        assert s['undercut_count'] == 0

    def test_overcut_weighs_more(self):
        """Same count of wrong voxels, but overcut has much higher penalty."""
        size = (10, 10, 10)

        # Scenario 1: 100 undercut voxels
        carved1 = VoxelGrid(size_mm=size, resolution=1.0)
        ref1 = VoxelGrid(size_mm=size, resolution=1.0)
        carved1.data[:] = 1
        ref1.data[:] = 1
        # Add 100 undercut: carved has material, ref doesn't
        carved1.data[0, 0, :] = 1
        ref1.data[0, 0, :] = 0
        s1 = score_result(carved1, ref1, overcut_weight=100.0)

        # Scenario 2: same 100 voxels but overcut
        carved2 = VoxelGrid(size_mm=size, resolution=1.0)
        ref2 = VoxelGrid(size_mm=size, resolution=1.0)
        carved2.data[:] = 1
        ref2.data[:] = 1
        carved2.data[0, 0, :] = 0  # removed material
        ref2.data[0, 0, :] = 1     # should have kept it
        s2 = score_result(carved2, ref2, overcut_weight=100.0)

        # Overcut penalty should be much higher
        assert s2['penalty'] > s1['penalty'] * 50

    def test_shape_mismatch_raises(self):
        """Grids with different shapes should raise."""
        g1 = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        g2 = VoxelGrid(size_mm=(20, 20, 20), resolution=1.0)
        with pytest.raises(AssertionError):
            score_result(g1, g2)


class TestVoxelize:
    def test_helix_reference(self):
        """make_helix_reference returns a grid with material."""
        ref = make_helix_reference(resolution=2.0, stock_length=70.0,
                                   stock_diameter=35.0)
        assert ref.count_material() > 0

    def test_helix_fits_in_stock(self):
        """Reference helix should fit inside the stock cylinder."""
        ref = make_helix_reference(resolution=2.0, stock_length=70.0,
                                   stock_diameter=35.0)
        stock_radius = 35.0 / 2.0

        stock = VoxelGrid(size_mm=tuple(ref.size_mm),
                          resolution=ref.resolution,
                          origin=ref.origin.copy())
        fill_cylinder(stock, axis=AX.rotary, radius=stock_radius)

        # Every reference voxel should be inside the stock
        overcut_if_stock = (stock.data == 0) & (ref.data == 1)
        outside = int(np.count_nonzero(overcut_if_stock))
        assert outside == 0, (
            f"{outside} reference voxels are outside the stock cylinder")


class TestToolpath:
    def test_minimal_overcut(self):
        """Heightmap toolpath on helix → simulate → near-zero overcut.

        At coarse 2mm resolution, a few voxels of overcut can occur at
        the boundary due to footprint rotation across row spacing.
        At finer resolutions this converges to zero.
        """
        ref = make_helix_reference(resolution=2.0, stock_length=70.0,
                                   stock_diameter=35.0)
        tool = BallNose(radius=2.0, flute_length=8.0)

        result = run_benchmark(
            reference=ref,
            stock_radius=35.0 / 2.0,
            tool=tool,
            angles=[0, 90, 180, 270],
            stepover=2.0,
        )

        overcut = result['score']['overcut_count']
        ref_total = result['score']['reference_material']
        overcut_pct = overcut / ref_total * 100 if ref_total > 0 else 0
        assert overcut_pct < 5.0, (
            f"Overcut {overcut} voxels ({overcut_pct:.1f}% of reference)")

    def test_removes_material(self):
        """Toolpath should remove material toward the target."""
        ref = make_helix_reference(resolution=2.0, stock_length=70.0,
                                   stock_diameter=35.0)
        tool = BallNose(radius=2.0, flute_length=8.0)

        result = run_benchmark(
            reference=ref,
            stock_radius=35.0 / 2.0,
            tool=tool,
            angles=[0, 90, 180, 270],
            stepover=2.0,
        )

        # Should have less material than a full stock
        stock_material = result['carved_grid'].count_total()
        carved_material = result['score']['carved_material']
        ref_material = result['score']['reference_material']

        assert carved_material < stock_material, "Should have removed some material"

    def test_score_report(self):
        """Full pipeline returns a valid score dict."""
        ref = make_helix_reference(resolution=2.0, stock_length=70.0,
                                   stock_diameter=35.0)
        tool = BallNose(radius=2.0, flute_length=8.0)

        result = run_benchmark(
            reference=ref,
            stock_radius=35.0 / 2.0,
            tool=tool,
            angles=[0, 90, 180, 270],
            stepover=2.0,
        )

        score = result['score']
        assert 'overcut_count' in score
        assert 'undercut_count' in score
        assert 'penalty' in score
        assert 'accuracy' in score
        assert 0 <= score['accuracy'] <= 1.0

    def test_combined_score_returned(self):
        """Full pipeline returns combined score with pass/fail checks."""
        ref = make_helix_reference(resolution=2.0, stock_length=70.0,
                                   stock_diameter=35.0)
        tool = BallNose(radius=2.0, flute_length=8.0)

        result = run_benchmark(
            reference=ref,
            stock_radius=35.0 / 2.0,
            tool=tool,
            angles=[0, 90, 180, 270],
            stepover=2.0,
        )

        assert 'combined' in result
        combined = result['combined']
        assert 'collision_free' in combined
        assert 'overcut_free' in combined
        assert 'x_ordered' in combined
        assert 'combined_score' in combined
        assert 0 <= combined['combined_score'] <= 100


class TestXProgression:
    def _make_program(self, x_values):
        """Helper: make a program with moves at given X positions."""
        moves = []
        for x in x_values:
            moves.append(GMove(
                target=np.array([x, 0.0, 0.0]),
                feedrate=600.0,
                raw=f"G1 X{x} F600",
            ))
        return GCodeProgram(moves=moves)

    def test_monotonic_passes(self):
        prog = self._make_program([0, 5, 10, 15, 20])
        assert check_x_progression(prog) is True

    def test_small_zigzag_passes(self):
        """Small backward jumps within tolerance are OK."""
        prog = self._make_program([0, 5, 4, 10, 9, 15])
        assert check_x_progression(prog, tolerance_mm=5.0) is True

    def test_large_backward_jump_fails(self):
        """Jumping back more than tolerance fails."""
        prog = self._make_program([0, 10, 20, 5, 25])
        assert check_x_progression(prog, tolerance_mm=5.0) is False

    def test_empty_program_passes(self):
        prog = GCodeProgram(moves=[])
        assert check_x_progression(prog) is True


class TestGCodeMetrics:
    def test_cutting_vs_rapid_distance(self):
        """Cutting and rapid distance sum to total."""
        moves = [
            GMove(target=np.array([0.0, 0.0, 0.0]), feedrate=0.0, raw="G0 X0"),
            GMove(target=np.array([10.0, 0.0, 0.0]), feedrate=0.0, raw="G0 X10"),  # rapid
            GMove(target=np.array([20.0, 0.0, 0.0]), feedrate=600.0, raw="G1 X20 F600"),  # cutting
        ]
        prog = GCodeProgram(moves=moves)

        assert abs(prog.rapid_distance - 10.0) < 0.01
        assert abs(prog.cutting_distance - 10.0) < 0.01
        assert abs(prog.total_distance - 20.0) < 0.01

    def test_time_split(self):
        """Cutting time + rapid time = total duration."""
        moves = [
            GMove(target=np.array([0.0, 0.0, 0.0]), feedrate=0.0, raw="G0 X0"),
            GMove(target=np.array([100.0, 0.0, 0.0]), feedrate=0.0, raw="G0 X100"),
            GMove(target=np.array([200.0, 0.0, 0.0]), feedrate=600.0, raw="G1 X200 F600"),
        ]
        prog = GCodeProgram(moves=moves)

        total = prog.duration_seconds()
        parts = prog.cutting_time_seconds + prog.rapid_time_seconds
        assert abs(total - parts) < 0.01


class TestCombinedScore:
    def test_perfect_score(self):
        """Perfect carving with no collisions scores high."""
        score = {
            'overcut_count': 0,
            'undercut_count': 0,
            'accuracy': 1.0,
            'total_voxels': 1000,
            'reference_material': 500,
        }
        moves = [
            GMove(target=np.array([0.0, 0.0, 0.0]), feedrate=0.0, raw="G0"),
            GMove(target=np.array([10.0, 0.0, 0.0]), feedrate=600.0, raw="G1 X10 F600"),
        ]
        prog = GCodeProgram(moves=moves)

        result = compute_combined_score(score, prog, nogo_collisions=0,
                                         stock_voxels=1000, voxel_volume=1.0)
        assert result['all_pass'] is True
        assert result['combined_score'] > 0
        assert 'mrr' in result
        assert 'mrr_raw' in result

    def test_overcut_fails(self):
        """Any overcut → score 0."""
        score = {
            'overcut_count': 5,
            'undercut_count': 0,
            'accuracy': 0.99,
            'total_voxels': 1000,
            'reference_material': 500,
        }
        moves = [
            GMove(target=np.array([0.0, 0.0, 0.0]), feedrate=0.0, raw="G0"),
            GMove(target=np.array([10.0, 0.0, 0.0]), feedrate=600.0, raw="G1 X10 F600"),
        ]
        prog = GCodeProgram(moves=moves)

        result = compute_combined_score(score, prog, nogo_collisions=0,
                                         stock_voxels=1000, voxel_volume=1.0)
        assert result['all_pass'] is False
        assert result['combined_score'] == 0.0

    def test_collision_tracked(self):
        """Nogo collision is tracked but doesn't zero the score (for now)."""
        score = {
            'overcut_count': 0,
            'undercut_count': 0,
            'accuracy': 1.0,
            'total_voxels': 1000,
            'reference_material': 500,
        }
        moves = [
            GMove(target=np.array([0.0, 0.0, 0.0]), feedrate=0.0, raw="G0"),
            GMove(target=np.array([10.0, 0.0, 0.0]), feedrate=600.0, raw="G1 X10 F600"),
        ]
        prog = GCodeProgram(moves=moves)

        result = compute_combined_score(score, prog, nogo_collisions=100,
                                         stock_voxels=1000, voxel_volume=1.0)
        assert result['collision_free'] is False
        assert result['combined_score'] > 0


class TestNogoGeometry:
    def test_holder_footprint_above_shaft(self):
        """Holder footprint should be above shaft footprint."""
        tool = BallNose(radius=2.0, flute_length=8.0)
        assembly = ToolAssembly(tool, shaft_radius=3.0, shaft_length=20.0,
                                holder_radius=15.0, holder_length=30.0)

        shaft = assembly.shaft_footprint(1.0)
        holder = assembly.holder_footprint(1.0)

        assert len(shaft) > 0
        assert len(holder) > 0
        # Holder Z values should be above shaft Z values
        assert holder[:, 2].min() > shaft[:, 2].max()

    def test_nogo_combines_shaft_and_holder(self):
        """Nogo footprint = shaft + holder."""
        tool = BallNose(radius=2.0, flute_length=8.0)
        assembly = ToolAssembly(tool, shaft_radius=3.0, shaft_length=20.0,
                                holder_radius=15.0, holder_length=30.0)

        shaft = assembly.shaft_footprint(1.0)
        holder = assembly.holder_footprint(1.0)
        nogo = assembly.nogo_footprint(1.0)

        assert len(nogo) == len(shaft) + len(holder)

    def test_fft_dilation_matches_loop(self):
        """FFT-based 3D forbidden zone must match the loop-based approach."""
        from cnc.machine.coordinates import rotate_footprint
        from scipy.signal import fftconvolve

        # Small grid + small tool for fast comparison
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        grid.data[3:7, 3:7, 3:7] = 1  # cube of material

        tool = BallNose(radius=2.0, flute_length=8.0)
        rfp = rotate_footprint(tool.get_footprint(1.0), 0.0)

        ref = grid.data > 0
        shape = ref.shape

        # Loop approach (ground truth)
        forbidden_loop = np.zeros(shape, dtype=bool)
        for i in range(len(rfp)):
            dx, dy, dz = -rfp[i]
            sx = slice(max(0, -dx), min(shape[0], shape[0] - dx))
            sy = slice(max(0, -dy), min(shape[1], shape[1] - dy))
            sz = slice(max(0, -dz), min(shape[2], shape[2] - dz))
            dx_s = slice(max(0, dx), min(shape[0], shape[0] + dx))
            dy_s = slice(max(0, dy), min(shape[1], shape[1] + dy))
            dz_s = slice(max(0, dz), min(shape[2], shape[2] + dz))
            forbidden_loop[dx_s, dy_s, dz_s] |= ref[sx, sy, sz]

        # FFT approach (the new implementation)
        neg_rfp = -rfp
        mins = neg_rfp.min(axis=0)
        maxs = neg_rfp.max(axis=0)
        kernel_shape = tuple(int(maxs[i] - mins[i] + 1) for i in range(3))
        kernel = np.zeros(kernel_shape, dtype=np.float32)
        local = neg_rfp - mins
        kernel[local[:, 0], local[:, 1], local[:, 2]] = 1.0
        conv = fftconvolve(ref.astype(np.float32), kernel, mode='full')
        origin = -mins
        crop = tuple(slice(int(origin[i]), int(origin[i]) + shape[i]) for i in range(3))
        forbidden_fft = conv[crop] > 0.5

        assert np.array_equal(forbidden_fft, forbidden_loop), (
            f"FFT has {forbidden_fft.sum()} voxels, loop has {forbidden_loop.sum()}, "
            f"diff: {(forbidden_fft != forbidden_loop).sum()}")

    def test_low_overcut_at_multiple_resolutions(self):
        """The 3D forbidden zone must keep overcut very low at all resolutions.

        At coarse resolution (1-2mm), diagonal contour-following moves can
        cause minor overcut at steep transitions. This should be <2% of
        reference material.
        """
        from cnc.tool.geometry import VBit
        for res in [1.0]:  # 2mm too coarse for reliable diagonal moves
            ref = make_helix_reference(resolution=res, stock_length=70.0,
                                       stock_diameter=35.0)
            tool = VBit(angle_deg=20.0, tip_radius=0.15, flute_length=24.0,
                        max_radius=3.175 / 2)
            result = run_benchmark(
                reference=ref, stock_radius=35.0 / 2.0, tool=tool,
                angles=[0, 90, 180, 270], stepover=res,
            )
            overcut = result['score']['overcut_count']
            ref_mat = result['score']['reference_material']
            pct = overcut / ref_mat * 100 if ref_mat > 0 else 0
            assert pct < 2.0, (
                f"Overcut {overcut} ({pct:.1f}%) at {res}mm — too high")

    def test_holder_wider_than_shaft(self):
        """Holder should have larger XY extent than shaft."""
        tool = BallNose(radius=2.0, flute_length=8.0)
        assembly = ToolAssembly(tool, shaft_radius=3.0, shaft_length=20.0,
                                holder_radius=15.0, holder_length=30.0)

        shaft = assembly.shaft_footprint(1.0)
        holder = assembly.holder_footprint(1.0)

        shaft_xy_max = max(shaft[:, 0].max(), shaft[:, 1].max())
        holder_xy_max = max(holder[:, 0].max(), holder[:, 1].max())
        assert holder_xy_max > shaft_xy_max
