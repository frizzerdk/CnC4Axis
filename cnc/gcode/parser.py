"""Parse G-code text into structured commands."""

import re
import numpy as np

from cnc.gcode.types import GMove, GCodeProgram


def parse_gcode(text: str, name: str = "unnamed") -> GCodeProgram:
    """Parse G-code text into a GCodeProgram.

    Supports G0 (rapid), G1 (linear feed), G28 (home).
    Tracks modal state: last position, feedrate, G-mode.
    """
    program = GCodeProgram(name=name)
    pos = np.array([0.0, 0.0, 0.0])
    feedrate = 0.0
    a_angle = 0.0
    mode = 0  # 0=rapid, 1=feed

    for line_num, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()

        # Strip comments (parentheses or semicolons)
        line = re.sub(r'\(.*?\)', '', line)
        line = re.sub(r';.*$', '', line)
        line = line.strip()

        if not line or line.startswith('%'):
            continue

        # Parse words: letter + number pairs
        words = re.findall(r'([A-Za-z])(-?[\d.]+)', line)
        if not words:
            continue

        word_dict = {}
        for letter, value in words:
            word_dict[letter.upper()] = float(value)

        # Handle G-codes
        if 'G' in word_dict:
            g = int(word_dict['G'])
            if g == 0:
                mode = 0
            elif g == 1:
                mode = 1
            elif g == 28:
                # Home — move to origin
                pos = np.array([0.0, 0.0, 0.0])
                a_angle = 0.0
                program.moves.append(GMove(
                    target=pos.copy(), feedrate=0.0, a_angle=a_angle,
                    line_number=line_num, raw=raw_line.strip(),
                ))
                continue

        # Handle M-codes (just skip for now — M3/M5 spindle on/off)
        if 'M' in word_dict and 'G' not in word_dict:
            # M-only lines — no movement
            continue

        # Update position from axis words
        moved = False
        if 'X' in word_dict:
            pos[0] = word_dict['X']
            moved = True
        if 'Y' in word_dict:
            pos[1] = word_dict['Y']
            moved = True
        if 'Z' in word_dict:
            pos[2] = word_dict['Z']
            moved = True
        if 'A' in word_dict:
            a_angle = word_dict['A']
            moved = True
        if 'F' in word_dict:
            feedrate = word_dict['F']

        if moved:
            fr = 0.0 if mode == 0 else feedrate
            program.moves.append(GMove(
                target=pos.copy(),
                feedrate=fr,
                a_angle=a_angle,
                line_number=line_num,
                raw=raw_line.strip(),
            ))

    return program
