---
title: Drawing on a board or paper with a held pen or marker
use_when: a pen, marker or brush already held tip-down draws, writes or marks something on a whiteboard, paper or another flat surface lying on the table
---
- What worked on 2026-12-05 (X5): a simple house, 8 cm walls with a roof, door and window, drawn with a blue whiteboard marker on a thin whiteboard lying on the table. Everything was in one go: touch the surface by feel at three points, then draw at 1 mm into it.
- Never take the drawing height from the cameras. They put a board's surface within about 5 mm and a held pen's tip within about 1 cm along the tool axis. Strokes planned 11-14 mm above the camera's board left no ink. The arm's own height is also off by several millimetres between places: three touches on a flat board came out 4 mm apart over 12 cm. Find the height by touching, at the places where the drawing will be.
- The touch tool is `python -m spar_real.draw --config CFG touch --at X Y ...` (X5). Each touch comes down in one slow straight line (2 mm/s) while it reads the joint torques. It stops as soon as the joints a vertical force at the tip turns (J4 the most) change, backs off 3 mm, and records where the force began.
  - Start each descent at least 1 cm above where the surface can be: the first 4-5 s of the descent learn the torques' noise.
  - Touch on the drawing's own lines: the touch leaves a dot of ink. For a figure, touch its two lowest corners and its top. `house --touch-first` does that.
  - Three touches make a plane. If it tilts more than 2 degrees, a touch was wrong; touch that point again (`touch --at X Y --add`).
- Draw 1 mm into the touched height. A felt tip gives about 1 mm under 1-3 N; the touch stops at about that force. Half a millimetre or less leaves broken lines where the plane is off a little.
- The drawing pen must point straight down, held along the tool axis (see the pen-from-holder entry). Keep the hand's orientation for the whole drawing.
- Move in straight lines only. Lift 1 cm between strokes: up, across, down. Stop at every corner, so corners stay sharp.
- A drawing has an up direction. Ask which side the viewers stand on. If nobody says, the drawing's top points toward the robot, so it reads upright for someone standing in front of the robot and facing it.
- Keep the drawing at least 2 cm inside the board's edges, and away from the board's tape or clips.
- The touched heights hold only while the pen stays where it is in the fingers. Touch again after the pen was regripped, pushed hard, or recapped.
- Do not judge contact from torques read at rest between small steps. On the X5, each stop leaves 20-60 counts of joint friction torque that differ from stop to stop. A 1 mm stepwise descent "felt" contact 3 cm above the board, three times.
