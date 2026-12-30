// What happens when nobody is watching, and what the commands do: the window fills with water, the
// sardines are removed, the puffer is unzipped, the crab walks off with the cursor, and `ls` pulls
// the plug

import type { Audio } from './audio.ts';
import type { Flecks } from './flecks.ts';
import type { Floor } from './floor.ts';
import type { Listing } from './listing.ts';
import type { Tank } from './tank.ts';
import { SARDINE, type FileKey, type Terminal } from './terminal.ts';

/** Seconds after the last touch that the idle story goes on. */
const RESUME = 8;
/** Seconds the crab keeps the cursor. */
const THEFT = 7;
/** Seconds until a removed file is back. */
const RESTORED = 13;
/** The water's height when the window is dry and when it is full, and how fast it rises and falls. */
const LEVEL = { dry: -1.12, full: 1.2, rise: 1.75, fall: 1.9 };

/** When the crab comes in, whoever watches. Whoever touches the glass before `HELD` holds the rest. */
const ENTRANCE = 1.5;
const HELD = 2;

/** What the shell says to a file nothing in the tank can swallow. */
const REFUSALS: Partial<Record<FileKey, string>> = {
  kelp: 'rm: kelp/: has put down roots',
  tuna: 'rm: tuna.mov: too big to swallow',
  turtle: 'rm: turtle.sh: shell is in use',
  crab: 'rm: crab.rs: still borrowed',
};

interface Removed {
  readonly file: FileKey;
  /** Seconds until it is restored, and what the tuna gained by it. */
  left: number;
  size: number;
}

export function createStory(parts: {
  terminal: Terminal;
  listing: Listing;
  tank: Tank;
  floor: Floor;
  flecks: Flecks;
  audio: Audio;
  room: { aspect: number };
}) {
  const { terminal, listing, tank, floor, flecks, audio, room } = parts;
  const { files } = terminal;
  const { crab } = floor;
  const keys = Object.keys(files) as FileKey[];
  const { puffer } = tank;
  let clock = 0;
  let quiet = Infinity;
  let level = LEVEL.dry;
  let draining = false;
  let puffed = 0;
  /** How fast the puffer swells. */
  let swell = 0;
  let answered = 0;
  /** What the crab is up to with the cursor. */
  let errand: 'none' | 'fetch' = 'none';
  /** Seconds until the crab, just refused to `rm`, goes for the cursor. */
  let offended = 0;
  /** Seconds left until it drops it. */
  let theft = 0;
  const removed: Removed[] = [];

  const begin = () => {
    clock = 0;
    level = LEVEL.dry;
    draining = false;
    answered = 0;
    puffed = 0;
    swell = 0;
    offended = 0;
    theft = 0;
    errand = 'none';
    removed.length = 0;
    terminal.reset();
    listing.reset();
    flecks.clear();
    floor.reset();
    tank.reset((file) => ({
      x: -room.aspect + Math.min(1.75, room.aspect),
      y: listing.heightOf(file),
    }));
  };

  const answer = (text: string, seconds: number) => {
    terminal.answer = text;
    answered = seconds;
  };
  /** The tuna grows by what it has gained, up to half as large again. */
  const gain = (size: number) => {
    files.tuna.size += size;
    tank.fatten(
      Math.min(0.42, ((files.tuna.size - files.tuna.starts) / files.sardines.starts) * 0.4),
    );
  };

  const remove = (file: FileKey) => {
    const refusal = REFUSALS[file];
    if (refusal) {
      answer(refusal, 3.4);
      if (file === 'crab') offended = 0.7;
      return;
    }
    tank.chase(file);
  };

  tank.events.meal = ({ prey: { file }, last }) => {
    const size = file === 'sardines' ? SARDINE : files[file].size;
    if (file === 'sardines') files.sardines.size -= SARDINE;
    if (last) files[file].present = false;
    gain(size);
    const back = removed.find((each) => each.file === file);
    if (back) {
      back.size += size;
      back.left = RESTORED;
    } else {
      removed.push({ file, left: RESTORED, size });
    }
    const { x, y, z } = tank.mouthOf(tank.tuna);
    for (let i = 0; i < (last ? 9 : 3); i++) flecks.bubble(x, y, z - 0.05);
    flecks.gain(size);
    audio.gulp();
  };

  const restore = ({ file, size }: Removed) => {
    files[file].present = true;
    if (file === 'sardines') files.sardines.size += size;
    gain(-size);
    removed.splice(
      removed.findIndex((each) => each.file === file),
      1,
    );
    tank.restore(file);
  };
  const caught = () => tank.hunted === undefined;
  const inflate = () => {
    if (files.puffer.present) puffed = 2.5;
    else answer('unzip: cannot find puffer.zip', 2.5);
  };
  const deflated = () => puffed === 0;

  const command = (file: FileKey) => {
    errand = 'none';
    offended = 0;
    const folder = files[file].mode.startsWith('d') ? '-r ' : '';
    terminal.answer = '';
    terminal.type(`rm ${folder}${files[file].name}`, () => remove(file), caught);
  };
  const reset = () => {
    terminal.answer = '';
    terminal.type('git reset --hard', () => {
      answer('HEAD is now at 5eaf00d', 9);
      draining = true;
    });
  };

  /** Each step of the idle story, as its time comes. Time stands still during a command or a hunt. */
  const steps: readonly (readonly [number, () => void])[] = [
    [ENTRANCE, () => (crab.goal = room.aspect * 0.6)],
    [2.9, () => files.sardines.present && command('sardines')],
    [3.2, () => (crab.goal = room.aspect * 0.4)],
    [4.8, () => terminal.type('unzip puffer.zip', inflate, deflated)],
    [5.3, () => command('crab')],
    [9.2, reset],
  ];

  return {
    begin,
    /** Rows of the listing printed so far. */
    get rows() {
      return clock * 60;
    },
    /** Height of the water on the glass. */
    get level() {
      return level;
    },
    /** Whether a command is under way, so another has to wait. */
    get busy() {
      return terminal.busy || tank.hunted !== undefined || draining;
    },
    /** Someone touched the glass. */
    visit() {
      quiet = 0;
    },
    remove: command,
    unzip: inflate,
    reset,

    update(dt: number) {
      const before = clock;
      const idle = quiet > RESUME;
      quiet += dt;
      // A visitor sees the window fill, and the rest waits until they have gone
      if (idle && !this.busy) clock += dt;
      else if (!idle) clock = Math.max(clock, Math.min(clock + dt, HELD));
      for (const [at, run] of steps) {
        if (before < at && clock >= at && (idle || at === ENTRANCE)) run();
      }

      if (draining) level = Math.max(LEVEL.dry, level - dt * LEVEL.fall);
      else if (clock > 0.4) level = Math.min(LEVEL.full, level + dt * LEVEL.rise);
      for (const file of keys) if (level > listing.heightOf(file) + 0.1) tank.release(file);
      if (draining && level <= LEVEL.dry) begin();

      if (terminal.update(dt)) audio.key();
      if (answered > 0) {
        answered -= dt;
        if (answered <= 0) terminal.answer = '';
      }

      puffed = files.puffer.present ? Math.max(0, puffed - dt) : 0;
      // Up with a bounce, and slowly down
      const stiff = puffed > 0 ? 130 : 16;
      swell += ((puffed > 0 ? 1 : 0) - puffer.card.puff) * stiff * dt;
      swell *= Math.exp(-dt * (puffed > 0 ? 9 : 8));
      puffer.card.puff = Math.max(0, puffer.card.puff + swell * dt);

      // The crab runs off with the cursor
      const spot = listing.cursor.x + 0.02;
      const near = Math.abs(crab.x - spot) < 0.04;
      if (offended > 0) {
        offended -= dt;
        if (offended <= 0) errand = 'fetch';
      }
      if (errand === 'fetch') {
        crab.goal = spot;
        if (near) {
          crab.holding = true;
          theft = THEFT;
          answer('error[E0382]: use of moved value: `cursor`', 2.8);
          crab.goal = room.aspect * 0.74;
          errand = 'none';
        }
      }
      // It keeps it while a command types itself, and drops it when it has had its fun
      theft = Math.max(0, theft - dt);
      if (theft === 0) crab.holding = false;

      crab.keen = errand === 'fetch';
      tank.hush(crab.keen || theft > THEFT - 2.8 || offended > 0);

      for (const each of removed) each.left -= dt;
      const back = removed.find(({ left }) => left <= 0);
      if (back && !this.busy) {
        terminal.answer = '';
        terminal.type(`git restore ${files[back.file].name}`, () => restore(back));
      }
    },
  };
}
