---
title: Parts that slide or turn (drawers, doors, lids, knobs)
use_when: the task opens, closes, turns on or off, or otherwise moves a part that is attached to a fixed body
---
- Find the motion first: a part on a rail moves along the normal of the face it is mounted on (measure a point on that face); a hinged part turns about an axis (measure two points along the hinge) and its handle follows an arc: approximate it with several short segments around the axis.
- Hold the handle, then move it along that path; then release and leave without catching the handle. Do not drag neighbouring parts (other drawers, other handles) with the palm.
- 'Open', 'close', 'on' mean to the end stop, and a stop is judged strictly: a part counts as closed only when it is held flush by its stop (a gap or angle of a few degrees means it is not closed), and as open only near its full travel. Do not accept a tolerance larger than a few millimetres or a degree. Take the travel from the part's own extents (depth of a drawer, radius of a door), command a little past the expected travel with if_blocked='continue', and check the log: if the tool was never stopped by resistance, the part did not reach its stop.
- A knob or button is turned or pressed with contact at its rim or face, not gripped like an object; put the fingers where they push in the direction of motion.
- Verify by measuring the part itself (its front face, its door edge), not the handle alone.
