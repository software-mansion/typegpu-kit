// The unseen hand: carries the pen to where it is wanted, leans it into a line, and loses hold of
// it when something knocks it away

type Three = [number, number, number];

const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** How the pen leans when it writes: from the tip up to the right, and toward the reader. */
const LEAN: Three = [0.5, -0.12, 0.62];
/** Seconds it flies once knocked away. */
const FLIGHT = 0.95;

export function createHand() {
  const tip: Three = [3, 1, 2];
  const speed: Three = [0, 0, 0];
  const goal: Three = [3, 1, 2];
  const way: Three = [...LEAN];
  /** Seconds left in the air after a knock, and how it tumbles. */
  let loose = 0;
  let tumble = 0;
  let spin = 0;
  let swirl = 0;

  return {
    tip,
    goal,
    get loose() {
      return loose > 0;
    },

    /** Knocks the pen out of the hand at `velocity`, to come down again. */
    toss([x, y, z]: Three, turns = 1) {
      if (loose > 0) return;
      loose = FLIGHT;
      speed[0] = x;
      speed[1] = y;
      speed[2] = z;
      spin = 0;
      tumble = turns * Math.PI * 2;
    },

    /** Takes hold of the pen again, wherever it flies. */
    grasp() {
      loose = 0;
      speed.fill(0);
    },

    /** Puts the pen at a point at once. */
    put(x: number, y: number, z: number) {
      goal[0] = tip[0] = x;
      goal[1] = tip[1] = y;
      goal[2] = tip[2] = z;
      speed.fill(0);
    },

    /** Carries the pen. `firm` is how closely it keeps to its goal: 1 while it writes. */
    update(dt: number, firm: number) {
      swirl += dt;
      if (loose > 0) {
        loose -= dt;
        speed[2] -= 13 * dt;
        for (let i = 0; i < 3; i++) tip[i]! += speed[i]! * dt;
        tip[2] = Math.max(tip[2], 0.5);
        spin = Math.min(spin + (dt / (FLIGHT * 0.92)) * tumble, tumble);
      } else {
        const rate = mix(7, 60, firm);
        for (let i = 0; i < 3; i++) {
          if (firm >= 1) {
            speed[i] = (goal[i]! - tip[i]!) / Math.max(dt, 1e-3);
            tip[i] = goal[i]!;
            continue;
          }
          for (let k = 0; k < 4; k++) {
            speed[i]! += (((goal[i]! - tip[i]!) * rate * rate - speed[i]! * rate * 2) * dt) / 4;
            tip[i]! += (speed[i]! * dt) / 4;
          }
        }
      }
      const drag = loose > 0 ? 0 : 0.018;
      const x =
        LEAN[0] + Math.sin(swirl * 1.3) * 0.03 - Math.max(Math.min(speed[0] * drag, 0.3), -0.3);
      const y =
        LEAN[1] + Math.cos(swirl * 1.1) * 0.03 - Math.max(Math.min(speed[1] * drag, 0.3), -0.3);
      const z = LEAN[2];
      const [c, s] = [Math.cos(spin), Math.sin(spin)];
      const turned: Three = loose > 0 ? [x * c - z * s, y + 0.25 * s, x * s + z * c] : [x, y, z];
      const long = Math.hypot(...turned);
      const ease = loose > 0 ? 1 : 1 - Math.exp(-dt * 12);
      for (let i = 0; i < 3; i++) way[i] = mix(way[i]!, turned[i]! / long, ease);
      return way;
    },
  };
}

export type Hand = ReturnType<typeof createHand>;
