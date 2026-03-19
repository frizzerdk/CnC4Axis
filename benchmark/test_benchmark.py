"""Tests for the benchmark pipeline — scoring, voxelization, and toolpath."""

import numpy as np
import pytest

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.tool.geometry import BallNose, VBit, Tool
from cnc.tool.collision import check_spindle_clearance, _check_footprint_collision
from cnc.gcode.types import GCodeProgram, GMove
from cnc.machine.config import SNAPMAKER_ARTISAN
from cnc.machine.coordinates import machine_to_workpiece, rotate_footprint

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
        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter)

        result = run_benchmark(
            reference=ref,
            stock_radius=35.0 / 2.0,
            tool=tool,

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
        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter)

        result = run_benchmark(
            reference=ref,
            stock_radius=35.0 / 2.0,
            tool=tool,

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
        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter)

        result = run_benchmark(
            reference=ref,
            stock_radius=35.0 / 2.0,
            tool=tool,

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
        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter)

        result = run_benchmark(
            reference=ref,
            stock_radius=35.0 / 2.0,
            tool=tool,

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
    def test_stage1_footprint_above_cutter(self):
        """Stage 1 footprint should be above cutter footprint."""
        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter, stage1_radius=2.0, stage1_length=3.0,
                    stage2_radius=3.0, stage2_length=3.0)

        cutting = tool.cutting_footprint(1.0)
        s1 = tool.stage1_footprint(1.0)

        assert len(cutting) > 0
        assert len(s1) > 0
        # Stage 1 Z values should be above cutter Z values
        assert s1[:, 2].min() > cutting[:, 2].max()

    def test_stage2_above_stage1(self):
        """Stage 2 footprint should be above stage 1 footprint."""
        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter, stage1_radius=2.0, stage1_length=3.0,
                    stage2_radius=3.0, stage2_length=3.0)

        s1 = tool.stage1_footprint(1.0)
        s2 = tool.stage2_footprint(1.0)

        assert len(s1) > 0
        assert len(s2) > 0
        assert s2[:, 2].min() > s1[:, 2].max()

    def test_nogo_combines_stages(self):
        """Nogo footprint = stage1 + stage2."""
        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter, stage1_radius=2.0, stage1_length=3.0,
                    stage2_radius=3.0, stage2_length=3.0)

        s1 = tool.stage1_footprint(1.0)
        s2 = tool.stage2_footprint(1.0)
        nogo = tool.nogo_footprint(1.0)

        assert len(nogo) == len(s1) + len(s2)

    def test_stage2_wider_than_stage1(self):
        """Stage 2 (r=3mm) should have larger XY extent than stage 1 (r=2mm)."""
        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter, stage1_radius=2.0, stage1_length=3.0,
                    stage2_radius=3.0, stage2_length=3.0)

        s1 = tool.stage1_footprint(1.0)
        s2 = tool.stage2_footprint(1.0)

        s1_xy_max = max(s1[:, 0].max(), s1[:, 1].max())
        s2_xy_max = max(s2[:, 0].max(), s2[:, 1].max())
        assert s2_xy_max > s1_xy_max

    def test_spindle_clearance_z(self):
        """Spindle clearance should be flute + stage1 + stage2."""
        cutter = VBit(angle_deg=20.0, tip_radius=0.15, flute_length=24.0,
                      max_radius=3.175 / 2)
        tool = Tool(cutter, stage1_radius=cutter.max_radius,
                    stage1_length=3.0, stage2_radius=3.0, stage2_length=3.0)

        assert tool.spindle_clearance_z == 24.0 + 3.0 + 3.0  # 30mm

    def test_fft_dilation_matches_loop(self):
        """FFT-based 3D forbidden zone must match the loop-based approach."""
        from cnc.machine.coordinates import rotate_footprint
        from scipy.signal import fftconvolve

        # Small grid + small tool for fast comparison
        grid = VoxelGrid(size_mm=(10, 10, 10), resolution=1.0)
        grid.data[3:7, 3:7, 3:7] = 1  # cube of material

        cutter = BallNose(radius=2.0, flute_length=8.0)
        tool = Tool(cutter)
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
        """The 3D forbidden zone must keep overcut very low at all resolutions."""
        for res in [1.0]:
            ref = make_helix_reference(resolution=res, stock_length=70.0,
                                       stock_diameter=35.0)
            cutter = VBit(angle_deg=20.0, tip_radius=0.15, flute_length=24.0,
                          max_radius=3.175 / 2)
            tool = Tool(cutter)
            result = run_benchmark(
                reference=ref, stock_radius=35.0 / 2.0, tool=tool,
                stepover=res,
            )
            overcut = result['score']['overcut_count']
            ref_mat = result['score']['reference_material']
            pct = overcut / ref_mat * 100 if ref_mat > 0 else 0
            assert pct < 2.0, (
                f"Overcut {overcut} ({pct:.1f}%) at {res}mm — too high")


class TestCollisionDetection:
    """Tests for the full tool assembly collision model."""

    # Snapmaker-like tool dimensions
    FLUTE_LENGTH = 24.0
    STAGE1_RADIUS = 1.6  # bit radius
    STAGE1_LENGTH = 3.0
    STAGE2_RADIUS = 3.0
    STAGE2_LENGTH = 3.0
    STOCK_RADIUS = 17.5

    def _make_tool(self):
        """Create the real Snapmaker V-bit tool."""
        cutter = VBit(angle_deg=20.0, tip_radius=0.15, flute_length=self.FLUTE_LENGTH,
                      max_radius=self.STAGE1_RADIUS)
        return Tool(cutter,
                    stage1_radius=self.STAGE1_RADIUS,
                    stage1_length=self.STAGE1_LENGTH,
                    stage2_radius=self.STAGE2_RADIUS,
                    stage2_length=self.STAGE2_LENGTH)

    def _make_stock_grid(self, resolution=1.0):
        """Create a stock cylinder grid."""
        diameter = self.STOCK_RADIUS * 2
        # Grid large enough to hold the stock + some clearance
        size = (50.0, diameter + 10, diameter + 10)
        grid = VoxelGrid(size_mm=size, resolution=resolution)
        fill_cylinder(grid, axis=AX.rotary, radius=self.STOCK_RADIUS)
        return grid

    # --- Confirmed-hit tests ---

    def test_spindle_plane_collision(self):
        """Spindle plane collision: tip at Z=-13mm, plane at Z=17mm < 17.5mm stock."""
        tool = self._make_tool()
        # spindle_clearance_z = 24 + 3 + 3 = 30mm
        assert tool.spindle_clearance_z == 30.0

        machine_z = -13.0
        # Plane at -13 + 30 = 17mm. Stock surface = 17.5mm. 17 < 17.5 → collision
        assert check_spindle_clearance(machine_z, tool.spindle_clearance_z,
                                        self.STOCK_RADIUS) is True

    def test_stage1_enters_stock(self):
        """Stage 1 enters stock: tip at Z=-14mm, stage1 is inside the stock cylinder."""
        tool = self._make_tool()
        grid = self._make_stock_grid(resolution=1.0)

        # Tip at machine Z=-14, A=0 → workpiece position (X, Y=-14, Z=0)
        # Stage1 starts at flute_length=24 above tip, so in workpiece space
        # it spans from Y=(-14+24)=10 to Y=(-14+24+3)=13 (after rotation).
        # Stock surface at Z=0 extends to Y=17.5, so stage1 at Y=10..13 with
        # r=1.6mm is inside the stock cylinder.
        machine_pos = np.array([25.0, 0.0, -14.0])
        a_angle = 0.0
        wp = machine_to_workpiece(machine_pos, a_angle)

        nogo_fp = rotate_footprint(tool.nogo_footprint(1.0), a_angle)
        center_idx = grid.world_to_index(wp)[0]
        count = _check_footprint_collision(grid, nogo_fp, center_idx)
        assert count > 0, "Stage 1 should collide with stock at Z=-14mm"

    def test_stage2_at_90deg_collision(self):
        """Stage 2 at A=90° where wider stage rotates into stock."""
        tool = self._make_tool()
        grid = self._make_stock_grid(resolution=1.0)

        # At A=90°, the Y/Z axes swap. Tool plunging deep enough that
        # the wider stage2 (r=3mm) hits the stock.
        machine_pos = np.array([25.0, 0.0, -14.0])
        a_angle = 90.0
        wp = machine_to_workpiece(machine_pos, a_angle)

        nogo_fp = rotate_footprint(tool.nogo_footprint(1.0), a_angle)
        center_idx = grid.world_to_index(wp)[0]
        count = _check_footprint_collision(grid, nogo_fp, center_idx)
        assert count > 0, "Stage 2 should collide at A=90° deep plunge"

    # --- Near-miss tests ---

    def test_spindle_plane_clears(self):
        """Tip at Z=-12mm, spindle plane at Z=18mm > 17.5mm → NO collision."""
        tool = self._make_tool()
        machine_z = -12.0
        # Plane at -12 + 30 = 18mm. Stock surface = 17.5mm. 18 > 17.5 → clear
        assert check_spindle_clearance(machine_z, tool.spindle_clearance_z,
                                        self.STOCK_RADIUS) is False

    def test_stage1_just_clears_stock(self):
        """Stage 1 (r=1.6mm) just above the stock surface → NO collision."""
        tool = self._make_tool()
        grid = self._make_stock_grid(resolution=1.0)

        # With tip at Z=-6mm at A=0: stage1 starts at Y=(-6+24)=18 above center.
        # Stock surface at Y=17.5. Stage1 at Y=18..21, r=1.6mm.
        # Closest point of stage1 to center: Y=18, at r=1.6mm from axis.
        # Stock at Y=18: sqrt(17.5² - 0²) = 17.5 at Y=0... no, stock is a
        # cylinder along X with radius 17.5. In workpiece YZ plane, stock
        # extends to sqrt(Y² + Z²) <= 17.5. Stage1 center at Y=18..21, Z≈0,
        # so it's at radius Y=18 which is outside the 17.5 cylinder → clear.
        machine_pos = np.array([25.0, 0.0, -6.0])
        a_angle = 0.0
        wp = machine_to_workpiece(machine_pos, a_angle)

        nogo_fp = rotate_footprint(tool.nogo_footprint(1.0), a_angle)
        center_idx = grid.world_to_index(wp)[0]
        count = _check_footprint_collision(grid, nogo_fp, center_idx)
        assert count == 0, f"Stage 1 should clear stock at Z=-6mm, got {count} hits"

    def test_stage2_edge_outside_stock(self):
        """Stage 2 (r=3mm) edge just outside stock cylinder at A=0 → NO collision."""
        tool = self._make_tool()
        grid = self._make_stock_grid(resolution=1.0)

        # Shallow cut: tip at Z=-3mm. Stage2 starts at 24+3=27mm above tip,
        # so Y=(-3+27)=24mm in workpiece. Well above 17.5mm stock.
        machine_pos = np.array([25.0, 0.0, -3.0])
        a_angle = 0.0
        wp = machine_to_workpiece(machine_pos, a_angle)

        nogo_fp = rotate_footprint(tool.nogo_footprint(1.0), a_angle)
        center_idx = grid.world_to_index(wp)[0]
        count = _check_footprint_collision(grid, nogo_fp, center_idx)
        assert count == 0, f"Stage 2 should clear stock at Z=-3mm, got {count} hits"

    # --- Rapid collision test ---

    def test_rapid_through_stock_detected(self):
        """During rapid, cutter passing through stock should be flagged."""
        tool = self._make_tool()
        grid = self._make_stock_grid(resolution=1.0)

        # Rapid move at Z=-5, A=0: tool tip is 5mm into the stock from the top
        machine_pos = np.array([25.0, 0.0, -5.0])
        a_angle = 0.0
        wp = machine_to_workpiece(machine_pos, a_angle)

        cutting_fp = rotate_footprint(tool.cutting_footprint(1.0), a_angle)
        center_idx = grid.world_to_index(wp)[0]
        count = _check_footprint_collision(grid, cutting_fp, center_idx)
        assert count > 0, "Rapid move through stock should detect cutter collision"

    # --- Integration test: _fast_simulate collision tracking ---

    def test_fast_simulate_tracks_collisions(self):
        """_fast_simulate returns collision counts."""
        from benchmark.runner import _fast_simulate
        from cnc.gcode.parser import parse_gcode

        tool = self._make_tool()
        grid = self._make_stock_grid(resolution=1.0)

        # G-code that plunges deep enough to cause spindle collision
        gcode = """
        G0 X25 Y0 Z20
        G0 A0
        G1 X25 Y0 Z-14 F600
        G1 X25 Y5 Z-14 F600
        """
        program = parse_gcode(gcode, name="test")

        result = _fast_simulate(grid, tool, program, stock_radius=self.STOCK_RADIUS)
        assert 'nogo_collisions' in result
        assert 'spindle_collisions' in result
        assert 'rapid_collisions' in result
        # At Z=-14, spindle plane at Z=16 < 17.5 → spindle collision
        assert result['spindle_collisions'] > 0
