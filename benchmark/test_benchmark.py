"""Tests for the benchmark pipeline — scoring, voxelization, and toolpath."""

import numpy as np
import pytest

from cnc.voxel.grid import VoxelGrid
from cnc.voxel.shapes import fill_cylinder
from cnc.tool.geometry import BallNose
from cnc.machine.config import SNAPMAKER_ARTISAN

from benchmark.score import score_result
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
