// What stands and walks on the tank's floor: the sand, the far wall, the weeds and the crab

import type { Cards } from './cards.ts';
import { CRAB, FLOOR, WALL, WEED, WEEDS } from './kinds.ts';
import { DEPTH, EYE, SAND } from './stage.ts';

/** How fast the crab walks, and runs with the cursor. */
const WALK = 0.85;
const RUN = 1.25;

export type Floor = ReturnType<typeof createFloor>;

export function createFloor(cards: Cards, room: { aspect: number }) {
  const crab = {
    card: cards.states[cards.span('crab')[0]]!,
    x: 0,
    goal: 0,
    /** Whether it is after the cursor, and whether it has it. */
    keen: false,
    holding: false,
    /** How much larger it stands for that, 0 to 1. */
    proud: 0,
  };
  crab.card.fill = 0.2;
  crab.card.haze = 0;

  const [weedAt, weedCount] = cards.span('weed');
  const weeds = cards.states.slice(weedAt, weedAt + weedCount);
  const wall = cards.states[cards.span('wall')[0]]!;
  const sand = cards.states[cards.span('sand')[0]]!;
  for (const weed of weeds) weed.fill = 0.16;
  wall.fill = 0.12;
  wall.haze = 0.55;
  sand.fill = 0.2;
  sand.haze = 1.35;
  let time = 0;

  /** Fits the scenery to the window. */
  const settle = (small: number) => {
    WEEDS.forEach(([x, z, tall, sunk], i) => {
      const { origin, right, up } = weeds[i]!;
      const height = tall * (0.75 + 0.25 * small);
      up.y = height / WEED.rows;
      right.x = up.y / 2;
      origin.x = (x * room.aspect * (EYE + z)) / EYE;
      origin.y = SAND - sunk + height / 2;
      origin.z = z;
    });
    const across = 2 * ((room.aspect * (EYE + DEPTH)) / EYE + 0.4);
    const cell = Math.max(WALL.cell / 2, across / WALL.columns);
    wall.right.x = cell;
    wall.up.y = cell * 2;
    wall.origin.y = SAND - 0.12 + cell * WALL.rows;
    wall.origin.z = DEPTH;
    sand.right.x = cell;
    sand.up.y = 0;
    sand.up.z = DEPTH / FLOOR.rows;
    sand.origin.y = SAND;
    sand.origin.z = DEPTH / 2;
  };

  return {
    crab,
    /** How far back card `index` is drawn. The sand lies under everything but the far wall. */
    depthOf(index: number) {
      const card = cards.states[index]!;
      return card === sand ? DEPTH - 0.01 : card.origin.z;
    },
    reset() {
      const beyond = room.aspect * 1.25;
      Object.assign(crab, { x: beyond, goal: beyond, keen: false, holding: false, proud: 0 });
      time = 0;
    },
    /** Walks the crab along the prompt's row at `prompt`. `wake` is 0 while the window is dry. */
    update(dt: number, small: number, wake: number, prompt: number) {
      time += dt;
      settle(small);
      const { card } = crab;
      const most = dt * (crab.holding ? RUN : WALK);
      const step = Math.max(-most, Math.min(most, crab.goal - crab.x));
      const proud = crab.keen || crab.holding ? 1 : 0;
      crab.proud += (proud - crab.proud) * (1 - Math.exp(-dt * 3));
      crab.x += step;
      card.size = CRAB.size * (0.7 + 0.3 * small) * (1 + crab.proud * 0.55);
      card.phase += dt * (Math.abs(step) > 1e-5 ? 7 : 1.1);
      card.gape += ((crab.holding ? 1 : 0.15) - card.gape) * (1 - Math.exp(-dt * 5));
      card.yaw = Math.sin(time * 0.6) * 0.25;
      card.shown = wake;
      const cell = (card.size * 0.98 * 2) / card.grid.x;
      card.right.x = cell;
      card.up.y = cell * 2;
      card.origin.x = crab.x;
      card.origin.y = prompt + 0.055 + card.size * 0.4;
      card.origin.z = 0.02;
      for (const each of [wall, sand, ...weeds]) each.shown = wake > 0 ? 1 : 0;
    },
  };
}
