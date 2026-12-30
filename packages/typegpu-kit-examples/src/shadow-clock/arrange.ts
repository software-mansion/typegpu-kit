// How deep each stone hangs. Any depth casts the same shadow, so each takes the one where it
// covers the fewest others, near the form the sculpture is to have. Plain numbers, without a GPU

import { PIECES, sizeOf, type Piece } from './digits.ts';
import { FORMS, type Form } from './forms.ts';
import { DRIFT, FOV, PITCH, YAW, type Layout } from './layout.ts';
import { middleOf } from './stones.ts';

/** World units the stones keep above the time, as the camera sees them at rest. */
const GAP = 0.22;
/** Depths a stone tries. */
const TRIES = 14;
/** What a stone's distance from its form's place counts for, against covering others. */
const FORMED = 0.9;
/** Half the width of a stone's shadow, in glyph units. */
const HALF = 0.24;

/** How far from the wall the camera stands. */
const distanceOf = ({ frame }: Layout) => frame[1] / 2 / Math.tan(FOV / 2);

/**
 * Returns the shares of the way from the sun to a point of the wall that its stone may hang at
 * without standing before the time, or on its whole ray if `across` the time. For a whole piece,
 * ask for its lowest point.
 */
export function reachOf(layout: Layout, across = false) {
  const { home, face, target } = layout;
  const [near, far] = layout.reach;
  const distance = distanceOf(layout);
  const eye = target[1] + Math.sin(PITCH) * distance;
  const top = face.center[1] + (sizeOf(face.stacked)[1] * face.scale) / 2 + GAP;
  return (y: number): readonly [near: number, far: number] => {
    /** Whether the eye sees the stone in front of the time, at the far end of its drift. */
    const covers = (hangs: number) => {
      const share = hangs * (1 + 1.6 * DRIFT);
      const closer = distance / (distance - home[2] * (1 - share));
      return eye + (home[1] + (y - home[1]) * share - eye) * closer < top;
    };
    if (across) return [near, far];
    let most = far;
    while (most > near + 0.05 && covers(most)) most -= 0.01;
    return [near, most];
  };
}

/** A disc on the wall as the camera sees it. */
type Spot = readonly [x: number, y: number, radius: number];

/** Returns where a camera turned by `yaw` sees a ball in the room, against the wall. */
function eyeAt(layout: Layout, yaw: number) {
  const { target } = layout;
  const distance = distanceOf(layout);
  const [sy, cy] = [Math.sin(yaw), Math.cos(yaw)];
  const [sp, cp] = [Math.sin(PITCH), Math.cos(PITCH)];
  return (x: number, y: number, z: number, radius: number): Spot => {
    const [dx, dy] = [x - target[0], y - target[1]];
    const back = dx * sy + z * cy;
    const closer = distance / (distance - (back * cp + dy * sp));
    return [(dx * cy - z * sy) * closer, (dy * cp - back * sp) * closer, radius * closer];
  };
}

/** How much two discs cover each other, from 0. */
const overlap = ([ax, ay, ar]: Spot, [bx, by, br]: Spot) =>
  Math.max(1 - Math.hypot(ax - bx, ay - by) / (ar + br), 0) ** 2;

/**
 * Returns how far along its ray each piece's stone hangs, as a share of the way from the sun.
 * It looks from the front, and from `turn` radians round. Stones `across` the time may hang
 * anywhere on their rays, also before it.
 */
export function arrange(
  pieces: readonly Piece[],
  layout: Layout,
  form: Form,
  turn: number,
  across: boolean,
): number[] {
  const { home, face } = layout;
  const [wide, high] = sizeOf(face.stacked);
  const reach = reachOf(layout, across);
  const eyes = [eyeAt(layout, YAW), eyeAt(layout, YAW + turn)];
  const placed = eyes.map((eye): Spot[] => [eye(...home, 0.3)]);

  const stones = pieces.map((piece, slot) => {
    const [x, y] = middleOf(piece);
    // The way to its farthest corner, for a stone is long
    const reaches = piece.map(([px, py]) => Math.hypot(px - x, py - y));
    const long = Math.max(...reaches);
    const [ex, ey] = piece[reaches.indexOf(long)]!;
    return { slot, x, y, long, ex, ey, low: Math.min(...piece.map(([, py]) => py)) };
  });

  const shares = pieces.map(() => 0);
  // The longest first, while there is room
  stones.sort((a, b) => b.long - a.long);
  for (const { slot, x, y, long, ex, ey, low } of stones) {
    const step = (((slot % PIECES) * 3 + Math.floor(slot / PIECES) * 4) % PIECES) / (PIECES - 1);
    const along = FORMS[form](
      (x - face.center[0]) / ((wide * face.scale) / 2),
      (y - face.center[1]) / ((high * face.scale) / 2),
      step * 2 - 1,
    );
    const [near, far] = reach(low);
    const half = HALF * face.scale;
    const out = Math.max(1 - half / long, 0);
    /** The two ends of the stone at `share`, as each eye sees them. */
    const seen = (share: number) =>
      eyes.map((eye) =>
        [-out, out].map((end) => {
          const [px, py] = [x + (ex - x) * end, y + (ey - y) * end];
          return eye(
            home[0] + (px - home[0]) * share,
            home[1] + (py - home[1]) * share,
            home[2] * (1 - share),
            half * share,
          );
        }),
      );
    let least = Infinity;
    let best: Spot[][] = [];
    for (let i = 0; i < TRIES; i++) {
      const t = i / (TRIES - 1);
      const share = near + (far - near) * t;
      const spots = seen(share);
      let cost = FORMED * (t - along) ** 2 * (far - near);
      spots.forEach((ends, k) => {
        for (const end of ends) for (const other of placed[k]!) cost += overlap(end, other);
      });
      if (cost < least) {
        least = cost;
        best = spots;
        shares[slot] = share;
      }
    }
    best.forEach((ends, k) => placed[k]!.push(...ends));
  }
  return shares;
}
