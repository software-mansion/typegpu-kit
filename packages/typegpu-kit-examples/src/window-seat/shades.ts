import { WINDOWS } from './atmosphere.ts';
import { OPEN, SHUT } from './shape.ts';

/** How hard a let-go shade runs to its stop, and how much of its speed the rails take. */
const PULL = 420;
const DRAG = 24;
/** Speed, in metres a second, over which a flick decides which way it runs. */
const FLICK = 0.5;
const MIDDLE = (OPEN + SHUT) / 2;

interface Shade {
  edge: number;
  speed: number;
  goal: number;
  held: boolean;
}

export type Shades = ReturnType<typeof createShades>;

/** Six shades on their rails: held, flicked, or running to a stop with a bounce and a click. */
export function createShades(clicked: (index: number, open: boolean, force: number) => void) {
  const all: Shade[] = Array.from({ length: WINDOWS }, () => ({
    edge: SHUT,
    speed: 0,
    goal: SHUT,
    held: false,
  }));

  return {
    all,
    /** 0 shut to 1 open. */
    openness: (index: number) => (all[index]!.edge - SHUT) / (OPEN - SHUT),
    isOpen: (index: number) => all[index]!.goal === OPEN,
    set(index: number, open: boolean) {
      all[index]!.goal = open ? OPEN : SHUT;
    },
    /** Leaves a shade ajar, `share` of the way up. */
    peek(index: number, share: number) {
      all[index]!.goal = SHUT + (OPEN - SHUT) * share;
    },
    grab(index: number) {
      all[index]!.held = true;
      all[index]!.speed = 0;
    },
    /** Lets go of a held shade without deciding where it runs. */
    drop(index: number) {
      all[index]!.held = false;
    },
    /** Drags a held shade's edge to `edge` over `dt` seconds. */
    pull(index: number, edge: number, dt: number) {
      const shade = all[index]!;
      const to = Math.min(Math.max(edge, SHUT), OPEN);
      const speed = (to - shade.edge) / Math.max(dt, 1 / 240);
      shade.speed += (speed - shade.speed) * (1 - Math.exp(-dt * 42));
      shade.edge = to;
    },
    release(index: number) {
      const shade = all[index]!;
      shade.held = false;
      const up = Math.abs(shade.speed) > FLICK ? shade.speed > 0 : shade.edge > MIDDLE;
      shade.goal = up ? OPEN : SHUT;
    },
    update(dt: number) {
      const steps = Math.max(1, Math.ceil(dt * 240));
      const step = dt / steps;
      all.forEach((shade, index) => {
        if (shade.held || (shade.edge === shade.goal && shade.speed === 0)) return;
        for (let k = 0; k < steps; k++) {
          shade.speed += ((shade.goal - shade.edge) * PULL - shade.speed * DRAG) * step;
          shade.edge += shade.speed * step;
          const past = shade.goal === OPEN ? shade.edge - OPEN : SHUT - shade.edge;
          if (past <= 0) continue;
          // It meets the stop: a click, and a bounce that dies away
          shade.edge = shade.goal;
          if (Math.abs(shade.speed) > 0.25)
            clicked(index, shade.goal === OPEN, Math.abs(shade.speed));
          shade.speed *= -0.22;
          if (Math.abs(shade.speed) < 0.12) shade.speed = 0;
        }
        if (Math.abs(shade.goal - shade.edge) < 1e-4 && Math.abs(shade.speed) < 1e-2) {
          shade.edge = shade.goal;
          shade.speed = 0;
        }
      });
    },
  };
}
