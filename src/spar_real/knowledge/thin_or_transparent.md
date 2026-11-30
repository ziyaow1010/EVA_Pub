---
title: Measuring thin, dark or transparent things
use_when: a point is on a thin part (peg, handle, rod, wire), a dark part, or a transparent object (glass, clear plastic), or a measurement came back implausible
---
- Depth sees through glass and misses thin dark parts: their measurement may be the background behind them. Check every length and distance against what the object can be.
- Each measured point also says where the camera ray through that pixel meets the table (ray_at_table_m) and, when something nearer lies in front of the background there, that nearer surface (nearest_surface_xyz_m).
- For a transparent object standing on the table, mark the centre of its base: ray_at_table_m is its position. Its rim height follows from a rim point straight above the base.
- For a thin part, mark it away from its edges; xyz_m is already the nearest surface there (background_xyz_m is what lies behind it). Measure the root of a peg (where it meets its support) rather than only its tip.
