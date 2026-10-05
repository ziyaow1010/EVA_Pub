---
title: Reach and arm posture
use_when: targets are far from the robot, high up, or the program is rejected or ends with position errors from stretching
---
- Poses far from the base need the wrist nearer to it: lean the approach so the hand points down and away from the robot rather than horizontally, or approach from the robot's side.
- A vertical hand puts the wrist above the tool point, a horizontal hand puts it behind: pick the one that keeps the wrist inside the reach for the whole motion, including the carry and the retreat.
- The reach check is on each waypoint; a straight line between two reachable poses can still be stretched in the middle: add a waypoint.
- If a waypoint is rejected for reach, change the approach or the grip point, not just the number.
