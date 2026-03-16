
 indexed 2d scalines
 At a fixed X position, with A locked at say 0°:
  - The tool moves along Y (across the top of the workpiece) while following the Z contour of the reference surface
  - This is a scanline — a Y-Z profile cut, like a 2D contour pass across the cross-section
  - Then rotate A by 90°, do another scanline at the same X
  - After all 4 angles, step to the next X

  So each "cut" is a line along Y that follows the surface — not a single plunge, not a sweep along X. The tool traces the cross-sectional profile of the reference at each (X, A) combination.

  Is that right?