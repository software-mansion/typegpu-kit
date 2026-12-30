// Who lives in the tank and what they are up to: where each swims, who gathers to food, who flees
// and who is swallowed. Plain numbers, written to the cards once a frame

import type { CardState, Cards, Grid } from './cards.ts';
import { LOOKS, SPECIES, type SpeciesName } from './species.ts';
import { DEPTH, EYE, SAND } from './stage.ts';
import { SARDINES, type FileKey } from './terminal.ts';

interface Kind {
  readonly file: FileKey;
  readonly name: string;
  readonly family: 'fish' | 'turtle';
  readonly species: SpeciesName | 'turtle';
  /** Half its length, columns of its grid and its cruising speed. */
  readonly size: number;
  readonly columns: number;
  readonly speed: number;
  /** Where in depth it likes to swim. */
  readonly depth: readonly [number, number];
}

const kind = (
  species: Kind['species'],
  file: FileKey,
  name: string,
  [size, columns, speed]: readonly [number, number, number],
  depth: readonly [number, number],
): Kind => ({
  family: species === 'turtle' ? 'turtle' : 'fish',
  species,
  file,
  name,
  size,
  columns,
  speed,
  depth,
});

const SCHOOL = Array.from({ length: SARDINES }, (_, i) =>
  kind('sardine', 'sardines', `0${i + 1}`, [0.19, 14, 0.42], [0.35, 1.3]),
);
const KINDS: readonly Kind[] = [
  kind('tuna', 'tuna', 'tuna.mov', [0.86, 46, 0.36], [0.3, 0.75]),
  kind('koi', 'koi', 'koi.json', [0.46, 30, 0.24], [0.2, 1.2]),
  kind('clown', 'clown', 'clown.gif', [0.34, 24, 0.27], [0.15, 0.9]),
  kind('angel', 'angel', 'angel.svg', [0.38, 24, 0.17], [0.7, 1.7]),
  kind('puffer', 'puffer', 'puffer.zip', [0.4, 28, 0.15], [0.3, 1.1]),
  kind('eel', 'env', '.env', [0.52, 36, 0.12], [1.35, 1.6]),
  ...SCHOOL,
  kind('turtle', 'turtle', 'turtle.sh', [0.6, 38, 0.18], [0.9, 1.7]),
];

/** Room round a creature in its tile, in half-lengths. */
const MARGIN = 1.1;
/** Half the height a creature takes up, in half-lengths. */
const extent = (species: Kind['species']) => {
  if (species === 'turtle') return 0.62;
  if (species === 'puffer') return 1;
  if (species === 'eel') return 0.24;
  const { body, tail, dorsal, anal } = LOOKS[species];
  return Math.max(tail[0], body[0] + Math.max(dorsal[2], anal) * 0.95) + 0.03;
};
const rowsOf = ({ species, columns }: Kind) =>
  Math.max(3, Math.ceil((columns / 2) * (extent(species) / MARGIN)));

/** The weeds: x as a share of the glass, depth, height, and how far their foot is sunk. */
const WEEDS = [
  [1.02, 0.12, 1.75, 0.3],
  [0.62, 1.5, 1.35, 0],
  [0.86, 1.05, 1.6, 0.05],
  [-0.92, 1.75, 1.5, 0],
  [0.18, 2.1, 1.1, 0],
  [-1.06, 0.3, 1.2, 0.25],
] as const;
const WEED = { columns: 20, rows: 40 };
const WALL = { columns: 220, rows: 42, cell: 0.084 };
const FLOOR = { columns: 220, rows: 32 };
const CRAB = { columns: 30, rows: 13, size: 0.23 };

/** Every card's grid: the fish come first, in the order of the kinds. */
export const GRIDS: readonly Grid[] = [
  ...KINDS.map((each) => ({
    family: each.family,
    columns: each.columns,
    rows: rowsOf(each),
    name: each.name,
  })),
  { family: 'crab', columns: CRAB.columns, rows: CRAB.rows },
  ...WEEDS.map(() => ({ family: 'weed', ...WEED }) as const),
  { family: 'wall', columns: WALL.columns, rows: WALL.rows },
  { family: 'sand', columns: FLOOR.columns, rows: FLOOR.rows },
];

type Point = { x: number; y: number; z: number };

export interface Swimmer {
  readonly card: CardState;
  readonly file: FileKey;
  /** Whether it takes its file's name from the listing, as the first of a school does. */
  readonly leads: boolean;
  /** Whether it pushes letters aside. */
  readonly large: boolean;
  readonly kind: Kind;
  readonly place: Point;
  readonly speed: Point;
  readonly goal: Point;
  /** Seconds until it picks another place to go. */
  bored: number;
  /** 0 while its name is in the listing, 1 once it is on its side. */
  named: number;
  /** Seconds it is still frightened for. */
  scared: number;
  /** Swallowed, or on the way down. */
  eaten: boolean;
  /** Out of the listing. */
  out: boolean;
  tilt: number;
}

export interface Meal {
  readonly prey: Swimmer;
  readonly hunter: Swimmer;
}

export type Tank = ReturnType<typeof createTank>;

/** Puts everything in place. `aspect` is read each frame: half the glass's width over its height. */
export function createTank(cards: Cards, room: { aspect: number }) {
  // An even, repeatable spread in place of chance
  let drawn = 0;
  const next = (low: number, high: number) => {
    drawn = (drawn + 0.754877666) % 1;
    return low + (high - low) * drawn;
  };

  /** Everything is smaller in a narrow window. */
  const scale = () => Math.min(1, Math.max(0.42, room.aspect / 1.62));

  const swimmers = KINDS.map((each, i): Swimmer => {
    const card = cards.states[i]!;
    if (each.species !== 'turtle') card.kind = SPECIES.indexOf(each.species);
    card.fill = 0.34;
    if (each.name.length < 3) card.name.w = Math.floor(card.grid.y / 2);
    return {
      card,
      kind: each,
      file: each.file,
      leads: each.file !== 'sardines' || each.name === '01',
      large: each.size > 0.4,
      place: { x: 0, y: 0, z: 1 },
      speed: { x: 0.1, y: 0, z: 0 },
      goal: { x: 1, y: 0, z: 1 },
      bored: 0,
      named: 0,
      scared: 0,
      eaten: false,
      out: false,
      tilt: 0,
    };
  });
  const [tuna] = swimmers as [Swimmer];
  const school = swimmers.filter(({ file }) => file === 'sardines');

  const [crabAt] = cards.span('crab');
  const crab = { card: cards.states[crabAt]!, x: 0, goal: 0, shown: 0, holding: false };
  crab.card.fill = 0.4;
  crab.card.haze = 0;

  const [weedAt, weedCount] = cards.span('weed');
  const weeds = cards.states.slice(weedAt, weedAt + weedCount);
  const wall = cards.states[cards.span('wall')[0]]!;
  const sand = cards.states[cards.span('sand')[0]]!;
  for (const weed of weeds) weed.fill = 0.3;
  wall.fill = 0.12;
  wall.haze = 0.55;
  sand.fill = 0.22;
  sand.haze = 0.8;

  const setScenery = () => {
    const small = scale();
    WEEDS.forEach(([x, z, tall, sunk], i) => {
      const { origin, right, up } = weeds[i]!;
      const away = (EYE + z) / EYE;
      const height = tall * (0.75 + 0.25 * small);
      up.y = height / WEED.rows;
      right.x = up.y / 2;
      origin.x = x * room.aspect * away;
      origin.y = SAND - sunk + height / 2;
      origin.z = z;
    });
    const away = (EYE + DEPTH) / EYE;
    const across = 2 * (room.aspect * away + 0.4);
    const cell = Math.max(WALL.cell / 2, across / WALL.columns);
    wall.right.x = cell;
    wall.up.y = cell * 2;
    wall.origin.x = 0;
    wall.origin.y = SAND - 0.12 + cell * WALL.rows;
    wall.origin.z = DEPTH;
    sand.right.x = cell;
    sand.up.y = 0;
    sand.up.z = DEPTH / FLOOR.rows;
    sand.origin.x = 0;
    sand.origin.y = SAND;
    sand.origin.z = DEPTH / 2;
  };

  /** Half the tank's width at a depth, as far as a swimmer of `size` goes. */
  const side = (z: number, size: number) =>
    Math.max(0.1, (room.aspect * (EYE + z)) / EYE - size * 0.55);

  const wander = (self: Swimmer) => {
    const { goal, kind: own, place } = self;
    goal.z = next(...own.depth);
    const reach = side(goal.z, own.size * scale());
    if (own.species === 'eel') {
      // Hidden: never far from the weeds
      goal.x = room.aspect * next(0.72, 1.12);
      goal.y = next(-0.72, -0.2);
    } else {
      goal.x = (place.x > 0 ? -1 : 1) * next(0.35, 1) * reach;
      goal.y = next(-0.62, 0.7);
    }
    self.bored = next(4, 9);
  };

  const events = { meal: undefined as ((meal: Meal) => void) | undefined };
  let hunt: { hunter: Swimmer; prey: Swimmer; since: number } | undefined;
  let time = 0;

  /** The front of a swimmer, where its mouth is. */
  const mouthOf = ({ place, card }: Swimmer) => {
    const reach = card.size * 0.98 * Math.cos(card.yaw);
    return { x: place.x + reach, y: place.y - card.size * 0.03, z: place.z };
  };

  return {
    swimmers,
    school,
    tuna,
    crab,
    events,
    mouthOf,
    scale,
    /** How far back card `index` is drawn. The sand lies under everything but the far wall. */
    depthOf(index: number) {
      const card = cards.states[index]!;
      return card === sand ? DEPTH - 0.01 : card.origin.z;
    },
    get hunting() {
      return hunt !== undefined;
    },

    /** Puts everyone back behind their file's name. */
    reset(rowOf: (file: FileKey) => { x: number; y: number }) {
      hunt = undefined;
      drawn = 0;
      time = 0;
      for (const self of swimmers) {
        const row = rowOf(self.file);
        const i = school.indexOf(self);
        self.place.x = row.x + (i > 0 ? ((i * 0.618) % 1) * 0.6 - 0.3 : 0);
        self.place.y = row.y + (i > 0 ? ((i * 0.38) % 1) * 0.3 - 0.15 : 0);
        self.place.z = self.kind.depth[0] + 0.12 + (i > 0 ? (i % 3) * 0.2 : 0);
        Object.assign(self.speed, { x: 0.12, y: 0, z: 0 });
        Object.assign(self, { bored: 0, named: 0, scared: 0, eaten: false, out: false, tilt: 0 });
        Object.assign(self.card, { shown: 0, suck: 0, puff: 0, gape: 0, yaw: 0.25 });
      }
      Object.assign(tuna.goal, { x: room.aspect * 0.62, y: -0.12, z: 0.42 });
      tuna.bored = 3.4;
      Object.assign(crab, { x: room.aspect * 1.25, goal: room.aspect * 1.25, holding: false });
      setScenery();
    },

    /** Lets a file's swimmers out of the listing. */
    release(file: FileKey) {
      for (const self of swimmers) {
        if (self.file !== file || self.out) continue;
        self.out = true;
        if (self !== tuna) wander(self);
        if (self !== tuna) self.goal.x = Math.abs(self.goal.x);
      }
    },

    /** Brings back a file that was removed, from beyond the glass's edge. */
    restore(file: FileKey) {
      for (const self of swimmers) {
        if (self.file !== file || !self.eaten) continue;
        self.eaten = false;
        self.card.suck = 0;
        self.card.shown = 0;
        self.place.x = side(self.place.z, 0) + self.kind.size * 2;
        wander(self);
      }
    },

    /** Sends the biggest after `prey`. */
    chase(prey: Swimmer) {
      hunt = { hunter: tuna, prey, since: 0 };
    },

    /** Frightens everyone away from a point of the glass. */
    startle(x: number, y: number) {
      hunt = undefined;
      for (const self of swimmers) {
        const { place, speed, kind: own } = self;
        const dx = place.x - x;
        const dy = place.y - y;
        const far = Math.hypot(dx, dy) + 0.05;
        const hard = 2.6 * Math.exp(-far * 0.7) * (own.species === 'turtle' ? 0.3 : 1);
        speed.x += (dx / far) * hard;
        speed.y += (dy / far) * hard * 0.6;
        speed.z += hard * 0.45;
        self.scared = 1.4;
        self.bored = 0;
      }
    },

    /** Moves everyone by `dt` seconds. `food` is where they gather, if there is any. */
    update(dt: number, food: Point | undefined, wake: number, prompt: number) {
      time += dt;
      setScenery();
      const small = scale();
      if (hunt) hunt.since += dt;

      swimmers.forEach((self, i) => {
        const { card, place, speed, goal, kind: own } = self;
        const size = own.size * small;
        const member = school.indexOf(self);
        card.size = size;
        card.shown = Math.min(1, card.shown + (self.out ? dt * 1.6 : 0));
        if (self.out) self.named = Math.min(1, self.named + dt * 1.15);
        card.lit = smooth(0.93, 1, self.named);

        if (self.eaten) {
          if (card.suck > 0) {
            card.suck = Math.min(1.4, card.suck + dt * 1.25);
            Object.assign(card.mouth, mouthOf(tuna));
            if (card.suck >= 1.4) card.shown = 0;
          }
          return;
        }
        if (!self.out) return;

        self.bored -= dt;
        self.scared = Math.max(0, self.scared - dt);
        const reached = Math.hypot(goal.x - place.x, goal.y - place.y) < size * 0.6;
        if (self.bored <= 0 || reached) wander(self);

        // Where it wants to be
        let { x, y, z } = goal;
        let pace = own.speed * (0.6 + 0.4 * small);
        const hunting = hunt?.hunter === self;
        const hunted = hunt?.prey === self;
        if (member > 0) {
          // The school keeps round its first
          const lead = school[0]!.eaten ? goal : school[0]!.place;
          const turn = i * 2.4 + time * 0.25;
          x = lead.x + Math.cos(turn) * 0.42 * small * (0.5 + (member % 3) * 0.3);
          y = lead.y + Math.sin(turn * 1.3) * 0.24 * small;
          z = lead.z + Math.sin(turn) * 0.25;
          pace *= 0.9;
        }
        if (food && self.scared === 0 && own.species !== 'eel') {
          const turn = i * 2.4 + time * 0.5;
          const ring = size * 0.9 + 0.1;
          x = food.x + Math.cos(turn) * ring;
          y = food.y + Math.sin(turn) * ring * 0.55;
          z = food.z + (own.size > 0.6 ? 0.45 : 0) + Math.sin(turn * 0.7) * 0.2;
          pace *= 2.1;
        }
        if (hunting) {
          const { prey } = hunt!;
          const lead = Math.sign(prey.place.x - place.x) || 1;
          x = prey.place.x - lead * size * 0.8;
          y = prey.place.y;
          z = prey.place.z;
          pace = 0.55 + hunt!.since * 1.15;
        }
        if (hunted) {
          const lead = Math.sign(place.x - tuna.place.x) || 1;
          x = place.x + lead;
          y = Math.sin(time * 7) * 0.3;
          z = 0.45;
          pace = 0.62;
        }
        if (self.scared > 0) pace *= 2.4;

        const [dx, dy, dz] = [x - place.x, y - place.y, z - place.z];
        const far = Math.hypot(dx, dy, dz) + 1e-3;
        const slow = hunting || hunted ? 1 : Math.min(1, far / (size * 1.4 + 0.05));
        const ease = 1 - Math.exp(-dt * (hunting ? 5 : self.scared > 0 ? 1.4 : 1.7));
        speed.x += ((dx / far) * pace * slow - speed.x) * ease;
        speed.y += ((dy / far) * pace * slow * 0.75 - speed.y) * ease;
        speed.z += ((dz / far) * pace * slow * 0.6 - speed.z) * ease;

        // Room between neighbours
        for (const other of swimmers) {
          if (other === self || other.eaten || !other.out || hunting || hunted) continue;
          const [ox, oy] = [place.x - other.place.x, (place.y - other.place.y) * 1.8];
          const oz = place.z - other.place.z;
          const gap = Math.hypot(ox, oy, oz) + 1e-3;
          const room_ = (size + other.kind.size * small) * 0.75;
          if (gap > room_) continue;
          const push = ((room_ - gap) / room_) * dt * 0.7;
          speed.x += (ox / gap) * push;
          speed.y += (oy / gap) * push * 1.4;
          speed.z += (oz / gap) * push;
        }
        place.x += speed.x * dt;
        place.y += speed.y * dt;
        place.z += speed.z * dt;
        place.z = Math.min(DEPTH - 0.35, Math.max(0.1 + size * 0.12, place.z));
        const top = 0.93 - size * 0.25;
        place.y = Math.min(top, Math.max(SAND + size * 0.42, place.y));
        if (hunted) {
          const edge = side(place.z, size) * 0.96;
          place.x = Math.min(edge, Math.max(-edge, place.x));
        }

        // Caught
        if (hunting) {
          const { prey, since } = hunt!;
          const front = mouthOf(self);
          const gap = Math.hypot(front.x - prey.place.x, front.y - prey.place.y);
          const open = gap < size * 0.75 ? 1 : 0;
          card.gape += (open - card.gape) * (1 - Math.exp(-dt * 12));
          if (gap < 0.16 + prey.card.size * 0.6 || since > 5) {
            prey.eaten = true;
            prey.card.suck = 0.01;
            hunt = undefined;
            self.bored = 0;
            events.meal?.({ prey, hunter: self });
          }
        } else {
          card.gape += (0 - card.gape) * (1 - Math.exp(-dt * 5));
        }

        // Heading, by the shorter way round, and leaning into a climb
        const rate = Math.hypot(speed.x, speed.y, speed.z);
        const heading = Math.atan2(speed.z * 0.55, speed.x || 1e-3);
        let turn = heading - card.yaw;
        turn -= Math.round(turn / (Math.PI * 2)) * Math.PI * 2;
        const most = dt * (hunting || self.scared > 0 ? 9 : 3.4);
        card.yaw += Math.min(most, Math.max(-most, turn * (1 - Math.exp(-dt * 7))));
        const climb = Math.max(-0.45, Math.min(0.45, speed.y / (rate + 0.12)));
        self.tilt += (climb * Math.cos(card.yaw) - self.tilt) * (1 - Math.exp(-dt * 4));

        const stroke = own.species === 'turtle' ? 1.5 + rate * 3 : 3.2 + (rate / size) * 5.5;
        card.phase += dt * stroke;
        card.swing = own.species === 'eel' ? 0.42 : Math.min(0.62, 0.3 + rate * 0.3);
        if (own.species === 'turtle') card.swing = 0.12;

        const cell = (size * MARGIN * 2) / card.grid.x;
        const [c, s] = [Math.cos(self.tilt) * cell, Math.sin(self.tilt) * cell];
        card.right.x = c;
        card.right.y = s;
        card.up.x = -s * 2;
        card.up.y = c * 2;
        Object.assign(card.origin, place);
      });

      // The crab walks sideways along the prompt
      const { card } = crab;
      const step = Math.max(-0.42 * dt, Math.min(0.42 * dt, crab.goal - crab.x));
      crab.x += step;
      card.size = CRAB.size * (0.7 + 0.3 * small);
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

function smooth(from: number, to: number, x: number) {
  const t = Math.min(1, Math.max(0, (x - from) / (to - from)));
  return t * t * (3 - 2 * t);
}
