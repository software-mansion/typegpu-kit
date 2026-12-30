// The delivery: the box that shuts over the donut, rides off on the scooter and opens on a crumb

import { quatn, vec3n } from 'wgpu-matrix';
import { CUES, land, mix, smooth } from './cues.ts';
import { ROUTE } from './donut.ts';
import { RACK, type Placed } from './props.ts';
import { pointAt, type Point, type Pose, type Turn } from './torus.ts';

/** The scooter's size on the planet, and the box's on the scooter. */
const SCOOTER = 1.6;
const PARCEL = 0.142 * SCOOTER;
/** Where on the ring the scooter rides: along the skyline, against the page. */
const RIDER = -Math.PI / 2;

export function createRide() {
  const box: Placed & { walls: number; lid: number; shown: boolean } = {
    at: [0, 0, 0],
    turn: quatn.identity(),
    size: 1,
    walls: 0,
    lid: 0,
    shown: false,
  };
  const scooter: Placed = { at: [0, 0, 0], turn: quatn.identity(), size: 1 };
  const { point, normal } = pointAt(RIDER, ROUTE.tube, 0);
  const ahead: Point = [-Math.sin(RIDER), 0, Math.cos(RIDER)];
  const upright = quatn.fromMat(
    new Float32Array([...ahead, 0, ...normal, 0, ...vec3n.cross(ahead, normal), 0]),
  );
  const rack: Point = [0, 0, 0];

  return {
    box,
    scooter,

    /**
     * Places both at a moment of the order. The planet leans by `flat`, and the box jumps by
     * `bump`. Returns how far the box is from the counter, 0, to the scooter, 1.
     */
    update(t: number, hands: boolean, pose: Pose, flat: Turn, bump: number) {
      const riding = hands
        ? 0
        : smooth(CUES.ride, CUES.ride + 0.45, t) - smooth(CUES.arrive, CUES.open, t);
      box.shown = !hands && t > CUES.box && t < CUES.night;
      const opened = land(CUES.open, CUES.open + 0.6, t);
      box.walls = land(CUES.box + 0.1, CUES.shut, t) * (1 - opened);
      const lifted = smooth(CUES.open - 0.1, CUES.open + 0.2, t);
      box.lid = smooth(CUES.shut - 0.16, CUES.shut, t) * (1 - lifted);
      quatn.fromEuler(0, -0.7, 0, 'xyz', box.turn);
      const rise = 1 - smooth(CUES.box, CUES.box + 0.22, t);
      vec3n.set(0, -0.68 - rise * 3 + bump * 0.12, 0, box.at);
      // Gone before the night opens behind the crumb
      box.size = 1 - smooth(CUES.night - 0.22, CUES.night, t);
      if (riding <= 0) return 0;

      quatn.multiply(flat, upright, scooter.turn);
      vec3n.scale(point, pose.scale, scooter.at);
      vec3n.transformQuat(scooter.at, flat, scooter.at);
      scooter.size = SCOOTER * smooth(0.6, 1, riding);
      vec3n.transformQuat(vec3n.scale(RACK, SCOOTER, rack), scooter.turn, rack);
      vec3n.add(rack, scooter.at, rack);
      vec3n.lerp(box.at, rack, riding, box.at);
      quatn.slerp(box.turn, scooter.turn, riding, box.turn);
      box.size = mix(1, PARCEL, riding);
      // The lid stands open while the driver eats
      const meal = smooth(CUES.eating, CUES.eating + 0.15, t);
      box.lid *= 1 - 0.42 * meal * (1 - smooth(CUES.arrive - 0.2, CUES.arrive, t));
      return riding;
    },
  };
}
