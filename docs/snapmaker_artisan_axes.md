# Snapmaker Artisan Coordinate System

## Linear Axes
| Axis | Controls | Positive | Negative |
|------|----------|----------|----------|
| X | Toolhead left/right (gantry) | Right | Left |
| Y | Bed front/back | Back | Front |
| Z | Spindle up/down | Up (retract) | Down (plunge) |

## Rotary Axis
| Axis | Type | Parallel To | Unit |
|------|------|-------------|------|
| A | Rotation | X-axis | Degrees |

The rotary module mounts left-to-right across the bed, parallel to X.
Workpiece is long along X, gripped by chucks at both ends.

## Work Origin (G54)
- Set by user: bit at center of stock, "Set Work Origin" on touchscreen
- Z=0 at stock surface; Z negative = cutting into material
- All G-code coordinates are relative to this origin
- Machine coordinates (G53) only used for parking/homing

## Key G-code
```
G0 A180       ; Rotate to 180 degrees (flip workpiece)
G0 Z30        ; Retract to safe height
G1 X10 Y5 Z-2 F1000  ; Linear move: 10mm right, 5mm back, 2mm plunge, 1000mm/min
```
