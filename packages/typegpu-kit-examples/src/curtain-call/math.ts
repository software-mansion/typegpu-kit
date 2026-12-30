/** `value`, kept from `low` to `high`. */
export const between = (value: number, low: number, high: number) =>
  Math.min(high, Math.max(low, value));

/** `t` from 0 to 1, starting and stopping gently. */
export const eased = (t: number) => t * t * (3 - 2 * t);

/** A place or a way, as the CPU keeps them. */
export type V3 = [number, number, number];
type Key<N extends number[]> = readonly [time: number, ...value: N];

/** Eases between keys, held before the first and after the last. */
export function along<N extends number[]>(time: number, keys: readonly Key<N>[]): N {
  let k = 0;
  while (k < keys.length - 1 && keys[k + 1]![0] <= time) k++;
  const [from, ...a] = keys[k]!;
  const next = keys[Math.min(k + 1, keys.length - 1)]!;
  const [until, ...b] = next;
  const t = until > from ? eased(Math.min(1, Math.max(0, (time - from) / (until - from)))) : 0;
  return a.map((v, i) => v + ((b[i] ?? v) - v) * t) as N;
}

export const add = (a: V3, x: number, y: number, z: number): V3 => [a[0] + x, a[1] + y, a[2] + z];
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const mix3 = (a: V3, b: V3, t: number): V3 => [
  mix(a[0], b[0], t),
  mix(a[1], b[1], t),
  mix(a[2], b[2], t),
];
