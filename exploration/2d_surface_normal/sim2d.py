"""2D cross-section simulation — faithful to machine kinematics.

The simulation works in MACHINE FRAME:
- The TOOL is at the top, moves in Y (horizontal) and Z (vertical/plunge).
  The tool does NOT rotate — its orientation is always the same.
- The WORKPIECE rotates by A-angle around the rotary axis center.

A G-code move like "G1 Y5 Z-3 A90" means:
- Move tool to Y=5mm, Z=-3mm in machine space
- Rotate workpiece to A=90 degrees

The tool removes material wherever it touches the (rotated) stock.

The 2D view shows the workpiece rotating while the tool comes in from above.

Usage: uv run python exploration/2d_surface_normal/sim2d.py
"""

import numpy as np
from numba import njit
from PIL import Image, ImageDraw
from pathlib import Path
from scipy.ndimage import label


OUTPUT = Path("exploration/2d_surface_normal/output")
OUTPUT.mkdir(parents=True, exist_ok=True)


# --- Configuration ---

RESOLUTION = 0.3  # mm per pixel
STOCK_RADIUS = 17.5  # mm

# Cutter geometry (V-bit)
TOOL_ANGLE_DEG = 20.0
TOOL_TIP_RADIUS = 0.15  # mm
TOOL_MAX_RADIUS = 3.175 / 2  # mm (1/8" shank = 1.5875mm)
TOOL_FLUTE_LENGTH = 24.0  # mm
TOOL_HALF_ANGLE = np.radians(TOOL_ANGLE_DEG / 2)
TOOL_TRANSITION_Z = (TOOL_MAX_RADIUS - TOOL_TIP_RADIUS) / np.tan(TOOL_HALF_ANGLE)  # ~8.15mm

# Attachment stages (above the flute)
STAGE1_RADIUS = TOOL_MAX_RADIUS  # 1.5875mm (collet, same as shank)
STAGE1_LENGTH = 3.0  # mm
STAGE2_RADIUS = 3.0  # mm (holder, wider)
STAGE2_LENGTH = 3.0  # mm

# Spindle clearance plane
SPINDLE_CLEARANCE_Z = TOOL_FLUTE_LENGTH + STAGE1_LENGTH + STAGE2_LENGTH  # 30mm


# --- Tool geometry (in machine frame — always points down) ---

def tool_half_width_mm(z_above_tip_mm):
    """V-bit half-width at z mm above the tip (cutter portion only)."""
    if z_above_tip_mm < 0:
        return 0.0
    if z_above_tip_mm <= TOOL_TRANSITION_Z:
        return TOOL_TIP_RADIUS + z_above_tip_mm * np.tan(TOOL_HALF_ANGLE)
    if z_above_tip_mm <= TOOL_FLUTE_LENGTH:
        return TOOL_MAX_RADIUS
    return 0.0  # above flute — not part of cutter


def assembly_half_width_mm(z_above_tip_mm):
    """Full assembly half-width at z mm above the tip.

    Returns (half_width_mm, zone) where zone is:
      'cutter', 'stage1', 'stage2', or 'spindle'
    """
    if z_above_tip_mm < 0:
        return 0.0, 'none'
    if z_above_tip_mm <= TOOL_TRANSITION_Z:
        r = TOOL_TIP_RADIUS + z_above_tip_mm * np.tan(TOOL_HALF_ANGLE)
        return r, 'cutter'
    if z_above_tip_mm <= TOOL_FLUTE_LENGTH:
        return TOOL_MAX_RADIUS, 'cutter'
    stage1_top = TOOL_FLUTE_LENGTH + STAGE1_LENGTH
    if z_above_tip_mm <= stage1_top:
        return STAGE1_RADIUS, 'stage1'
    stage2_top = stage1_top + STAGE2_LENGTH
    if z_above_tip_mm <= stage2_top:
        return STAGE2_RADIUS, 'stage2'
    return float('inf'), 'spindle'


def tool_footprint_array():
    """Pre-compute V-bit CUTTER footprint as (N, 2) int array of (dy, dz) offsets.

    Only the cutting portion (flute). dz >= 0 means above the tip.
    The cutter is effectively infinite for material removal purposes —
    we extend to SPINDLE_CLEARANCE_Z to catch all collisions.
    """
    max_z_pix = int(SPINDLE_CLEARANCE_Z / RESOLUTION) + 5
    offsets = []
    for dz in range(max_z_pix + 1):
        z_mm = dz * RESOLUTION
        hw, zone = assembly_half_width_mm(z_mm)
        if zone == 'spindle':
            # Spindle plane: full width of canvas (effectively infinite)
            hw = STOCK_RADIUS * 2
        hw_pix = int(np.ceil(hw / RESOLUTION))
        for dy in range(-hw_pix, hw_pix + 1):
            if abs(dy * RESOLUTION) <= hw:
                offsets.append((dy, dz))
    return np.array(offsets, dtype=np.int32)


def assembly_footprints():
    """Pre-compute separate footprints for each zone, for rendering.

    Returns dict of zone_name -> (N, 2) int array of (dy, dz) offsets.
    """
    zones = {'cutter': [], 'stage1': [], 'stage2': [], 'spindle': []}
    max_z_pix = int(SPINDLE_CLEARANCE_Z / RESOLUTION) + 10
    for dz in range(max_z_pix + 1):
        z_mm = dz * RESOLUTION
        hw, zone = assembly_half_width_mm(z_mm)
        if zone == 'none':
            continue
        if zone == 'spindle':
            hw = STOCK_RADIUS * 2  # draw wide but not infinite
        hw_pix = int(np.ceil(hw / RESOLUTION))
        for dy in range(-hw_pix, hw_pix + 1):
            if abs(dy * RESOLUTION) <= hw:
                zones[zone].append((dy, dz))
    return {k: np.array(v, dtype=np.int32) if v else np.zeros((0, 2), dtype=np.int32)
            for k, v in zones.items()}


@njit(cache=True)
def _stamp_jit(material, footprint, tip_my, tip_mz,
                a_deg, cy, cz, h, w):
    """JIT stamp: tool removes any material it touches. Simple physics."""
    a_rad = a_deg * (np.pi / 180.0)
    cos_a = np.cos(a_rad)
    sin_a = np.sin(a_rad)
    removed = 0
    n = footprint.shape[0]

    for i in range(n):
        dy_pix = footprint[i, 0]
        dz_pix = footprint[i, 1]
        m_iz = tip_my + dy_pix
        m_iy = tip_mz - dz_pix

        # Machine pixel → workpiece pixel
        dy = m_iy - cy
        dz = m_iz - cz
        wy = dy * cos_a - dz * sin_a + cy
        wz = dy * sin_a + dz * cos_a + cz
        wiy = int(round(wy))
        wiz = int(round(wz))

        if 0 <= wiy < h and 0 <= wiz < w:
            if material[wiy, wiz] == 1:
                material[wiy, wiz] = 0
                removed += 1

    return removed


# --- World (workpiece) to machine frame transforms ---

def world_to_machine(wy, wz, a_deg, center_y, center_z):
    """Transform workpiece coords to machine coords at angle A.

    The workpiece rotates by A degrees around (center_y, center_z).
    Returns (machine_y, machine_z) in pixel coordinates.
    """
    # Translate to origin
    dy = wy - center_y
    dz = wz - center_z
    # Rotate by -A (workpiece rotates by A, so machine sees -A)
    a_rad = np.radians(-a_deg)
    my = dy * np.cos(a_rad) - dz * np.sin(a_rad) + center_y
    mz = dy * np.sin(a_rad) + dz * np.cos(a_rad) + center_z
    return my, mz


def machine_to_world(my, mz, a_deg, center_y, center_z):
    """Transform machine coords to workpiece coords at angle A.

    Inverse of world_to_machine.
    """
    dy = my - center_y
    dz = mz - center_z
    a_rad = np.radians(a_deg)
    wy = dy * np.cos(a_rad) - dz * np.sin(a_rad) + center_y
    wz = dy * np.sin(a_rad) + dz * np.cos(a_rad) + center_z
    return wy, wz


# --- Simulation engine ---

class Sim2D:
    """2D cross-section simulation engine.

    The stock grid is in WORKPIECE frame (doesn't rotate).
    The tool position is in MACHINE frame.
    At each step, the tool's machine-frame footprint is transformed
    to workpiece coords using the current A-angle, and material is removed.
    """

    def __init__(self, stock, reference, center_y, center_z):
        # material grid: 1 = material present, 0 = air
        # The tool removes material — it doesn't know or care about reference.
        self.material = stock.copy()
        self.reference = reference.copy()  # only used for post-processing colors
        self.cy = center_y
        self.cz = center_z
        self.h, self.w = stock.shape
        self.footprint = tool_footprint_array()
        self.total_removed = 0

        # Current machine state
        self.tool_y = 0.0  # mm
        self.tool_z = float(STOCK_RADIUS + 5)  # mm, start above stock
        self.a_angle = 0.0  # degrees

    def step(self, tool_y_mm, tool_z_mm, a_deg):
        """Move tool to (y, z) at angle A. Remove material along the way.

        Interpolates between current and target position, stamping the
        tool at each intermediate point with the JIT kernel.
        """
        dy_mm = tool_y_mm - self.tool_y
        dz_mm = tool_z_mm - self.tool_z
        da = a_deg - self.a_angle
        dist_pix = np.sqrt(dy_mm**2 + dz_mm**2) / RESOLUTION
        a_steps = abs(da) / 1.0
        n_steps = max(1, int(max(dist_pix, a_steps)))

        removed = 0

        for s in range(n_steps + 1):
            t = s / n_steps
            y = self.tool_y + t * dy_mm
            z = self.tool_z + t * dz_mm
            a = self.a_angle + t * da

            tip_my = self.cz + int(y / RESOLUTION)
            tip_mz = self.cy - int(z / RESOLUTION)

            r = _stamp_jit(self.material, self.footprint,
                            tip_my, tip_mz, a,
                            self.cy, self.cz, self.h, self.w)
            removed += r

        self.tool_y = tool_y_mm
        self.tool_z = tool_z_mm
        self.a_angle = a_deg
        self.total_removed += removed
        return removed

    def remaining(self):
        """Undercut: material present where reference says remove."""
        return int(np.sum((self.material == 1) & (self.reference == 0)))

    def overcut_count(self):
        """Overcut: material absent where reference says keep."""
        return int(np.sum((self.material == 0) & (self.reference == 1)))


# --- Rendering (machine frame view — tool at top, workpiece rotates) ---

@njit(cache=True)
def _render_rotated(material, ref_original, a_deg, cy, cz, h, w, out_rgb):
    """JIT: render rotated workpiece using INVERSE mapping (no aliasing).

    For each OUTPUT pixel (machine frame), find which WORKPIECE pixel
    maps to it. This eliminates the dotted aliasing from forward mapping.

    Colors:
      Green:  material=1, ref=1 → reference intact
      White:  material=1, ref=0 → undercut
      Red:    material=0, ref=1 → overcut
      Dark:   material=0, ref=0 → correctly removed
    """
    # Inverse: machine pixel → workpiece pixel (rotate by +A, not -A)
    a_rad = a_deg * (np.pi / 180.0)
    cos_a = np.cos(a_rad)
    sin_a = np.sin(a_rad)

    for miy in range(h):
        for miz in range(w):
            # Machine pixel → workpiece pixel
            dy = miy - cy
            dz = miz - cz
            wiy = int(round(dy * cos_a - dz * sin_a + cy))
            wiz = int(round(dy * sin_a + dz * cos_a + cz))

            if 0 <= wiy < h and 0 <= wiz < w:
                m = material[wiy, wiz]
                r = ref_original[wiy, wiz]

                if m and r:
                    out_rgb[miy, miz, 0] = 40
                    out_rgb[miy, miz, 1] = 190
                    out_rgb[miy, miz, 2] = 40
                elif m and not r:
                    out_rgb[miy, miz, 0] = 200
                    out_rgb[miy, miz, 1] = 200
                    out_rgb[miy, miz, 2] = 180
                elif not m and r:
                    out_rgb[miy, miz, 0] = 240
                    out_rgb[miy, miz, 1] = 30
                    out_rgb[miy, miz, 2] = 30


@njit(cache=True)
def _render_rotated_offset(material, ref_original, a_deg, cy, cz, h, w,
                             canvas_h, canvas_w, oy, out_rgb):
    """JIT: render rotated workpiece with vertical offset into canvas."""
    a_rad = a_deg * (np.pi / 180.0)
    cos_a = np.cos(a_rad)
    sin_a = np.sin(a_rad)

    for miy_local in range(h):
        for miz in range(w):
            miy_canvas = miy_local + oy
            if miy_canvas < 0 or miy_canvas >= canvas_h:
                continue
            # Machine pixel → workpiece pixel
            dy = miy_local - cy
            dz = miz - cz
            wiy = int(round(dy * cos_a - dz * sin_a + cy))
            wiz = int(round(dy * sin_a + dz * cos_a + cz))

            if 0 <= wiy < h and 0 <= wiz < w:
                m = material[wiy, wiz]
                r = ref_original[wiy, wiz]

                if m and r:
                    out_rgb[miy_canvas, miz, 0] = 40
                    out_rgb[miy_canvas, miz, 1] = 190
                    out_rgb[miy_canvas, miz, 2] = 40
                elif m and not r:
                    out_rgb[miy_canvas, miz, 0] = 200
                    out_rgb[miy_canvas, miz, 1] = 200
                    out_rgb[miy_canvas, miz, 2] = 180
                elif not m and r:
                    out_rgb[miy_canvas, miz, 0] = 240
                    out_rgb[miy_canvas, miz, 1] = 30
                    out_rgb[miy_canvas, miz, 2] = 30


_ASSEMBLY_CACHE = None

def _get_assembly_footprints():
    """Cached assembly footprints for rendering."""
    global _ASSEMBLY_CACHE
    if _ASSEMBLY_CACHE is None:
        _ASSEMBLY_CACHE = assembly_footprints()
    return _ASSEMBLY_CACHE


# Zone colors: (R, G, B) for each tool assembly part
ZONE_COLORS = {
    'cutter':  (180, 50, 50),    # dark red — active cutting
    'stage1':  (200, 180, 40),   # yellow — collet (nogo)
    'stage2':  (220, 130, 30),   # orange — holder (nogo)
    'spindle': (180, 40, 40),    # dark red — spindle plane
}


def render_machine_view(sim, tool_y_mm=None, tool_z_mm=None, a_deg=None):
    """Render in machine frame. Workpiece rotates, tool fixed at top.

    Tool assembly drawn with distinct colors per zone:
    - Cutter: dark red
    - Stage 1 (collet): yellow
    - Stage 2 (holder): orange
    - Spindle plane: dark red line
    """
    if tool_y_mm is None:
        tool_y_mm = sim.tool_y
    if tool_z_mm is None:
        tool_z_mm = sim.tool_z
    if a_deg is None:
        a_deg = sim.a_angle

    h, w = sim.h, sim.w

    # Use a larger canvas so the tool assembly is visible above the stock
    margin = int((SPINDLE_CLEARANCE_Z + 5) / RESOLUTION) + 10
    canvas_h = h + margin
    canvas_w = w
    rgb = np.full((canvas_h, canvas_w, 3), 25, dtype=np.uint8)
    rgb[:, :, 2] = 40

    # Offset: workpiece renders shifted down by margin
    oy = margin

    # Render rotated workpiece (shifted down)
    _render_rotated_offset(sim.material, sim.reference, a_deg,
                            sim.cy, sim.cz, h, w, canvas_h, canvas_w, oy, rgb)

    # Draw tool assembly with per-zone colors
    tip_my = sim.cz + int(tool_y_mm / RESOLUTION)  # horizontal pixel
    tip_mz = oy + sim.cy - int(tool_z_mm / RESOLUTION)  # vertical pixel in canvas

    zones = _get_assembly_footprints()
    for zone_name in ['spindle', 'stage2', 'stage1', 'cutter']:  # back to front
        fp = zones[zone_name]
        cr, cg, cb = ZONE_COLORS[zone_name]
        for k in range(fp.shape[0]):
            dy_pix = fp[k, 0]
            dz_pix = fp[k, 1]
            px = tip_my + dy_pix  # horizontal
            py = tip_mz - dz_pix  # vertical (dz>0 = up toward spindle)
            if 0 <= py < canvas_h and 0 <= px < canvas_w:
                # Blend: 60% zone color + 40% existing
                rgb[py, px, 0] = min(255, int(rgb[py, px, 0]) * 2 // 5 + cr * 3 // 5)
                rgb[py, px, 1] = min(255, int(rgb[py, px, 1]) * 2 // 5 + cg * 3 // 5)
                rgb[py, px, 2] = min(255, int(rgb[py, px, 2]) * 2 // 5 + cb * 3 // 5)

    # Tip dot (bright yellow)
    if 0 <= tip_mz < canvas_h and 0 <= tip_my < canvas_w:
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                py, px = tip_mz + dz, tip_my + dy
                if 0 <= py < canvas_h and 0 <= px < canvas_w:
                    rgb[py, px] = [255, 255, 50]

    # Spindle plane line (horizontal line across full width at spindle Z)
    spindle_py = tip_mz - int(SPINDLE_CLEARANCE_Z / RESOLUTION)
    if 0 <= spindle_py < canvas_h:
        for px in range(canvas_w):
            rgb[spindle_py, px, 0] = 200
            rgb[spindle_py, px, 1] = 50
            rgb[spindle_py, px, 2] = 50

    # Scale up
    scale = 4
    small_img = Image.fromarray(rgb, 'RGB')
    img = small_img.resize((canvas_w * scale, canvas_h * scale), Image.NEAREST)
    draw = ImageDraw.Draw(img)

    # Stock circle outline
    r_px = int(STOCK_RADIUS / RESOLUTION) * scale
    cx_px = sim.cz * scale
    cy_px = (oy + sim.cy) * scale
    draw.ellipse([cx_px - r_px, cy_px - r_px, cx_px + r_px, cy_px + r_px],
                 outline=(60, 60, 35), width=1)

    # Axis center marker
    draw.line([cx_px-5, cy_px, cx_px+5, cy_px], fill=(100, 100, 100))
    draw.line([cx_px, cy_px-5, cx_px, cy_px+5], fill=(100, 100, 100))

    return img


# --- Scene setup ---

def make_scene(n_blobs=4, blob_radius=3.0, blob_distance=9.0):
    """Create a 2D scene with circular blobs arranged evenly around the center.

    Args:
        n_blobs: number of reference blobs
        blob_radius: radius of each blob in mm
        blob_distance: distance from center to each blob center in mm

    Returns:
        stock, reference, planning_reference, cy, cz
        - reference: the real shape (separate blobs)
        - planning_reference: blobs connected by bridges (for collision planning)
    """
    grid_size = int((STOCK_RADIUS * 2 + 4) / RESOLUTION)
    cy, cz = grid_size // 2, grid_size // 2

    # Stock: filled circle
    stock = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for iy in range(grid_size):
        for iz in range(grid_size):
            dy = (iy - cy) * RESOLUTION
            dz = (iz - cz) * RESOLUTION
            if np.sqrt(dy**2 + dz**2) <= STOCK_RADIUS:
                stock[iy, iz] = 1

    # Reference: n circular blobs at equal angular spacing
    ref = np.zeros_like(stock)
    blob_centers = []
    for b in range(n_blobs):
        angle = 2 * np.pi * b / n_blobs
        by_mm = blob_distance * np.sin(angle)
        bz_mm = blob_distance * np.cos(angle)
        blob_centers.append((by_mm, bz_mm))
        for iy in range(grid_size):
            for iz in range(grid_size):
                dy = (iy - cy) * RESOLUTION - by_mm
                dz = (iz - cz) * RESOLUTION - bz_mm
                if np.sqrt(dy**2 + dz**2) <= blob_radius:
                    ref[iy, iz] = 1

    # Planning reference: real blobs + bridges to center (for collision planning only)
    plan_ref = ref.copy()
    for by_mm, bz_mm in blob_centers:
        dist = np.sqrt(by_mm**2 + bz_mm**2)
        n_steps = int(dist / RESOLUTION) + 1
        for s in range(n_steps + 1):
            t = s / n_steps
            py = cy + int(round(by_mm / RESOLUTION * t))
            pz = cz + int(round(bz_mm / RESOLUTION * t))
            if 0 <= py < grid_size and 0 <= pz < grid_size:
                plan_ref[py, pz] = 1

    return stock, ref, plan_ref, cy, cz


# --- Tests ---

def test_no_cut_above_stock(stock, reference, cy, cz):
    """Tool above stock should remove nothing."""
    sim = Sim2D(stock, reference, cy, cz)
    before = sim.remaining()
    sim.step(0.0, STOCK_RADIUS + 5, 0.0)  # well above
    sim.step(10.0, STOCK_RADIUS + 5, 0.0)  # move Y, still above
    after = sim.remaining()
    assert after == before, f"Tool above stock removed {before - after} pixels!"
    print("  PASS: no cut above stock")


def test_plunge_removes_material(stock, reference, cy, cz):
    """Plunging into stock at A=0 should remove material."""
    sim = Sim2D(stock, reference, cy, cz)
    before = sim.remaining()
    sim.step(0.0, STOCK_RADIUS + 2, 0.0)  # above stock
    sim.step(0.0, 0.0, 0.0)  # plunge to center
    after = sim.remaining()
    removed = before - after
    assert removed > 0, "Plunge didn't remove any material!"
    print(f"  PASS: plunge removed {removed} pixels")


def test_rotation_removes_ring(stock, reference, cy, cz):
    """Plunging then rotating should carve a ring."""
    sim = Sim2D(stock, reference, cy, cz)
    before = sim.remaining()
    sim.step(0.0, 5.0, 0.0)  # plunge to Z=5 at A=0
    sim.step(0.0, 5.0, 90.0)  # rotate 90 degrees
    sim.step(0.0, 5.0, 180.0)
    sim.step(0.0, 5.0, 270.0)
    sim.step(0.0, 5.0, 360.0)
    after = sim.remaining()
    removed = before - after
    assert removed > 100, f"Rotation only removed {removed} — should carve a ring!"
    print(f"  PASS: rotation ring removed {removed} pixels")


def test_overcut_detected(stock, reference, cy, cz):
    """Plunging through reference material should destroy it (overcut)."""
    sim = Sim2D(stock, reference, cy, cz)
    # Find a position where reference material exists
    ref_pts = np.argwhere(reference > 0)
    if len(ref_pts) == 0:
        print("  SKIP: no reference material")
        return
    # Plunge right through a reference blob
    ry, rz = ref_pts[len(ref_pts)//2]
    tool_y = (rz - cz) * RESOLUTION
    tool_z = (cy - ry) * RESOLUTION
    sim.step(tool_y, STOCK_RADIUS + 2, 0.0)
    sim.step(tool_y, tool_z, 0.0)
    oc = sim.overcut_count()
    assert oc > 0, "Overcut not detected!"
    print(f"  PASS: overcut detected ({oc} pixels)")


def test_cuts_at_different_angles(stock, reference, cy, cz):
    """Plunging at different A angles should all remove material."""
    for a in [0, 90, 180, 270]:
        sim = Sim2D(stock, reference, cy, cz)
        sim.step(0.0, 5.0, float(a))
        assert sim.total_removed > 0, f"A={a} removed nothing!"
    print(f"  PASS: all angles remove material")


def run_tests():
    print("=== 2D Simulation Tests ===")
    stock, ref, _plan_ref, cy, cz = make_scene()
    test_no_cut_above_stock(stock, ref, cy, cz)
    test_plunge_removes_material(stock, ref, cy, cz)
    test_rotation_removes_ring(stock, ref, cy, cz)
    test_overcut_detected(stock, ref, cy, cz)
    test_cuts_at_different_angles(stock, ref, cy, cz)
    print("All tests passed.\n")


# --- Demo ---

def demo_simple_cuts():
    """Demo: plunge then rotate 360. Saves frames for inspection."""
    stock, ref, _plan_ref, cy, cz = make_scene()
    sim = Sim2D(stock, ref, cy, cz)
    initial = sim.remaining()
    print(f"Demo: {initial} pixels to remove")

    frames = [render_machine_view(sim)]

    # Simple toolpath: plunge at A=0, then rotate 360
    moves = [
        (0.0, STOCK_RADIUS + 2, 0.0, "retract"),
        (0.0, 5.0, 0.0, "plunge A=0"),
    ]
    for a in range(5, 365, 5):
        moves.append((0.0, 5.0, float(a), f"rotate A={a}"))

    for y, z, a, desc in moves:
        removed = sim.step(y, z, a)
        img = render_machine_view(sim)
        frames.append(img)
        if removed > 0:
            print(f"  {desc}: removed={removed} remain={sim.remaining()}")

    print(f"  Final: {sim.remaining()} remaining, {sim.overcut_count()} overcut")

    # Save key frames as individual PNGs for inspection
    for i in [0, 2, 10, 20, 40, 60, len(frames)-1]:
        if i < len(frames):
            frames[i].save(OUTPUT / f"sim2d_frame_{i:03d}.png")

    final = render_machine_view(sim)
    frames.extend([final] * 10)

    frames[0].save(OUTPUT / "sim2d_demo.gif", save_all=True,
                   append_images=frames[1:], duration=50, loop=0)
    print(f"  -> sim2d_demo.gif ({len(frames)} frames)")

    final.save(OUTPUT / "sim2d_demo_final.png")
    print(f"  -> sim2d_demo_final.png")


if __name__ == "__main__":
    run_tests()
    demo_simple_cuts()
