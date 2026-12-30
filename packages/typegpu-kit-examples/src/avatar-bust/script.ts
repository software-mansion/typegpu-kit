// What happens on the wall while nobody touches it: a cursor of its own crosses it, picks on one
// member and leaves, and they are left to each other

/** Seconds a round takes. */
export const ROUND = 10.4;

/** Whom the cursor picks on, round by round. */
export const STARS = [5, 4, 7, 6] as const;

/** Where the cursor is headed: a point of the wall from 0 to 1, or the member it picks on. */
type Stop = readonly [x: number, y: number] | 'star';

/** The cursor's stops, with when it leaves the last one and when it gets there. */
const PATH: readonly { readonly from: number; readonly by: number; readonly to: Stop }[] = [
  { from: 0, by: 0, to: [0.97, 0.12] },
  { from: 0.05, by: 0.5, to: [0.03, 0.5] },
  { from: 0.95, by: 1.4, to: [0.97, 0.12] },
  { from: 1.8, by: 2.3, to: 'star' },
  { from: 5.7, by: 6.15, to: [0.52, 0.52] },
  { from: 6.4, by: 6.9, to: [0.6, 1.2] },
];

/** When the cursor is on the wall, and on its star; when it clicks; and while the star is out. */
export const SHOWN: readonly [number, number] = [0, 6.8];
export const HOVER: readonly [number, number] = [2.15, 5.85];
export const CLICK = 2.45;
export const LOOM: readonly [number, number] = [3, 5.75];
/** When one of them reacts to nothing at all, and from when they stare at you again. */
export const OUTBURST = 7.1;
export const STARE = 9.7;

export const within = (t: number, [from, to]: readonly [number, number]) => t >= from && t < to;

/** The cursor's place at `t`, in wall coordinates, with `star` where the one picked on is. */
export function cursorAt(
  t: number,
  star: readonly [number, number],
  out: { x: number; y: number },
) {
  const placeOf = (stop: Stop) => (stop === 'star' ? star : stop);
  let [x, y] = placeOf(PATH[0]!.to);
  for (const { from, by, to } of PATH) {
    if (t <= from) break;
    const [nextX, nextY] = placeOf(to);
    const s = by > from ? Math.min((t - from) / (by - from), 1) : 1;
    // Off fast, then settling, as a hand moves
    const eased = 1 - (1 - s) ** 3;
    // Along an arc, not a ruler
    const bow = Math.sin(eased * Math.PI) * 0.06;
    x += (nextX - x) * eased;
    y += (nextY - y) * eased + bow * (nextX > x ? -1 : 1);
  }
  out.x = x;
  out.y = y;
}
