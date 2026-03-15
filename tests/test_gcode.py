"""Tests for G-code parsing and generation."""

import numpy as np
import pytest

from cnc.gcode.parser import parse_gcode
from cnc.gcode.types import GCodeProgram
from cnc.gcode.generator import facing_pass, rotary_facing


class TestParser:
    def test_empty(self):
        prog = parse_gcode("")
        assert len(prog.moves) == 0

    def test_comments_only(self):
        prog = parse_gcode("; comment\n(another comment)\n%\n")
        assert len(prog.moves) == 0

    def test_g0_rapid(self):
        prog = parse_gcode("G0 X10 Y20 Z5")
        assert len(prog.moves) == 1
        m = prog.moves[0]
        np.testing.assert_array_almost_equal(m.target, [10, 20, 5])
        assert m.is_rapid

    def test_g1_feed(self):
        prog = parse_gcode("G1 X10 Y20 Z5 F600")
        assert len(prog.moves) == 1
        m = prog.moves[0]
        np.testing.assert_array_almost_equal(m.target, [10, 20, 5])
        assert not m.is_rapid
        assert m.feedrate == 600.0

    def test_modal_state(self):
        """G0/G1 mode persists across lines."""
        prog = parse_gcode("G1 F600\nX10\nX20\nG0\nX30")
        assert len(prog.moves) == 3
        assert prog.moves[0].feedrate == 600.0  # G1
        assert prog.moves[1].feedrate == 600.0  # still G1
        assert prog.moves[2].is_rapid  # G0

    def test_a_axis(self):
        prog = parse_gcode("G0 A90\nG0 X10")
        assert prog.moves[0].a_angle == 90.0
        assert prog.moves[1].a_angle == 90.0  # A persists

    def test_incremental_position(self):
        """Position updates incrementally."""
        prog = parse_gcode("G0 X10 Y20 Z5\nG0 X30")
        assert len(prog.moves) == 2
        np.testing.assert_array_almost_equal(prog.moves[1].target, [30, 20, 5])

    def test_g28_home(self):
        prog = parse_gcode("G0 X10 Y20 Z5\nG28")
        assert len(prog.moves) == 2
        np.testing.assert_array_almost_equal(prog.moves[1].target, [0, 0, 0])

    def test_line_numbers_preserved(self):
        prog = parse_gcode("\n\nG0 X10\n\nG1 X20 F600\n")
        assert prog.moves[0].line_number == 3
        assert prog.moves[1].line_number == 5

    def test_raw_text_preserved(self):
        prog = parse_gcode("G0 X10 Y20 ; move to start")
        assert "G0 X10 Y20" in prog.moves[0].raw


class TestProgram:
    def test_total_distance(self):
        prog = parse_gcode("G0 X0 Y0 Z0\nG0 X10 Y0 Z0")
        assert abs(prog.total_distance - 10.0) < 0.01

    def test_cutting_moves(self):
        prog = parse_gcode("G0 X10\nG1 X20 F600\nG0 X30\nG1 X40 F600")
        assert prog.cutting_moves == 2

    def test_duration(self):
        # G1 X10 at F600 (600mm/min = 10mm/s) -> 1 second
        prog = parse_gcode("G0 X0\nG1 X10 F600")
        assert abs(prog.duration_seconds() - 1.0) < 0.1


class TestGenerator:
    def test_facing_pass(self):
        prog = facing_pass(x_range=(-10, 10), y_range=(-5, 5),
                           z_surface=10, z_cut=8, stepover=2.0)
        assert len(prog.moves) > 0
        assert prog.cutting_moves > 0
        assert prog.name == "facing_pass"

    def test_rotary_facing(self):
        prog = rotary_facing(x_range=(-10, 10), y_range=(-5, 5),
                             z_surface=10, z_cut=8, angles=[0, 90, 180, 270])
        assert len(prog.moves) > 0
        # Should have moves at each angle
        angles_seen = set()
        for m in prog.moves:
            if m.a_angle is not None:
                angles_seen.add(m.a_angle)
        assert 0.0 in angles_seen
        assert 90.0 in angles_seen
        assert 180.0 in angles_seen
        assert 270.0 in angles_seen

    def test_facing_pass_z_range(self):
        """All cutting moves should be at or below z_surface."""
        prog = facing_pass(x_range=(-10, 10), y_range=(-5, 5),
                           z_surface=10, z_cut=8, safe_z=15)
        for m in prog.moves:
            if not m.is_rapid:
                assert m.target[2] <= 10.0 + 0.01
