/** Seconds into a strike each of its flashes comes, and how bright it is. */
const FLASHES = [
  [0, 1],
  [0.13, 0.7],
  [0.31, 0.9],
] as const;

export type Lightning = ReturnType<typeof createLightning>;

/** Strikes that come in stutters: when somebody calls one, or by themselves if let. */
export function createLightning(struck: () => void) {
  let since = 9;
  let wait = 1.4;
  let count = 0;

  const strike = () => {
    since = 0;
    count++;
    // Uneven gaps, the same each time the scene runs
    wait = 1.1 + ((count * 0.618) % 1) * 1.8;
    struck();
  };

  return {
    strike,
    /** Which strike this is, for a bolt's shape and place. */
    get count() {
      return count;
    },
    /** 0 to 1.2, by how the last strike's flashes die away. */
    get flash() {
      const lit = FLASHES.map(([at, size]) =>
        since < at ? 0 : size * Math.exp((at - since) * 13),
      );
      return Math.min(
        lit.reduce((sum, each) => sum + each),
        1.2,
      );
    },
    /** `loose` lets the next one strike by itself. */
    update(dt: number, loose: boolean) {
      since += dt;
      if (!loose) return;
      wait -= dt;
      if (wait < 0) strike();
    },
  };
}
