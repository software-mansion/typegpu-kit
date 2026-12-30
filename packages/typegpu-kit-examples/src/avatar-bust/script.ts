// What happens on the wall while nobody touches it: a cursor of its own crosses it, picks on one
// member and leaves, and they are left to each other

/** Seconds a round takes. */
export const ROUND = 13.2;

/** Where the cursor is headed: a point of the wall from 0 to 1, or the member it picks on. */
type Stop = readonly [x: number, y: number] | 'star';

/** The cursor's stops, with when it leaves the last one and when it gets there. */
const PATH: readonly { readonly from: number; readonly by: number; readonly to: Stop }[] = [
  { from: 0, by: 0, to: [1.12, 0.7] },
  { from: 0.35, by: 0.85, to: [0.03, 0.5] },
  { from: 1.35, by: 1.85, to: [0.97, 0.1] },
  { from: 2.3, by: 2.85, to: 'star' },
  { from: 5.4, by: 5.9, to: [0.52, 0.52] },
  { from: 6.4, by: 6.95, to: [0.6, 1.2] },
];

/** While the member it picked on doubts it, and while that member leans out to have a look. */
export const DOUBT: readonly [number, number] = [3.05, 6.6];
export const LOOM: readonly [number, number] = [3.55, 5.75];
/** From when they stare at you again, and when one of them reacts to nothing at all. */
export const STARE = 12;
export const OUTBURST = 8.6;
/** When the cursor is on the wall. */
export const SHOWN: readonly [number, number] = [0.35, 6.9];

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
