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
  let answered = 0;
  /** What the crab is up to with the cursor. */
  let errand: 'none' | 'fetch' = 'none';
  const removed: Removed[] = [];

  const begin = () => {
    clock = 0;
    level = LEVEL.dry;
    draining = false;
    puffed = 0;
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

  const remove = (file: FileKey) => {
    const refusal = REFUSALS[file];
    if (refusal) {
      terminal.answer = refusal;
      answered = 3.5;
      return;
    }
    tank.chase(file);
  };

  tank.events.meal = ({ prey: { file }, last }) => {
    const size = file === 'sardines' ? SARDINE : files[file].size;
    if (file === 'sardines') files.sardines.size -= SARDINE;
    if (last) files[file].present = false;
    files.tuna.size += size;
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
    files.tuna.size -= size;
    tank.restore(file);
  };
  const caught = () => tank.hunted === undefined;
  const inflate = () => {
    puffed = 3.4;
  };

  const command = (file: FileKey) => {
    const folder = files[file].mode.startsWith('d') ? '-r ' : '';
    terminal.answer = '';
    terminal.type(`rm ${folder}${files[file].name}`, () => remove(file), caught);
  };
  const relist = () => {
    terminal.type('ls -la', () => {
      draining = true;
    });
  };

  /** Each step of the idle story, as its time comes. */
  const steps: readonly (readonly [number, () => void])[] = [
    [ENTRANCE, () => (crab.goal = room.aspect * 0.6)],
    [2.9, () => command('sardines')],
    [6, () => (crab.goal = -room.aspect * 0.25)],
    [7, () => terminal.type('unzip puffer.zip', inflate)],
    [9.2, () => (errand = 'fetch')],
    [12.6, relist],
  ];

  return {
    begin,
    /** Height of the water on the glass. */
    get level() {
      return level;
    },
    /** Someone touched the glass. */
    visit() {
      quiet = 0;
    },
    remove: command,
    unzip: inflate,
    relist,

    update(dt: number) {
      const before = clock;
      const idle = quiet > RESUME;
      quiet += dt;
      // A visitor sees the window fill, and the rest waits until they have gone
      clock = idle ? clock + dt : Math.max(clock, Math.min(clock + dt, HELD));
      for (const [at, run] of steps) {
        if (before < at && clock >= at && (idle || at === ENTRANCE)) run();
      }

      if (draining) level = Math.max(LEVEL.dry, level - dt * LEVEL.fall);
      else if (clock > 0.25) level = Math.min(LEVEL.full, level + dt * LEVEL.rise);
      for (const file of keys) if (level > listing.heightOf(file) + 0.1) tank.release(file);
      if (draining && level <= LEVEL.dry) begin();

      if (terminal.update(dt)) audio.key();
      if (answered > 0) {
        answered -= dt;
        if (answered <= 0) terminal.answer = '';
      }

      puffed = Math.max(0, puffed - dt);
      const ease = 1 - Math.exp(-dt * (puffed > 0 ? 7 : 2.2));
      puffer.card.puff += ((puffed > 0 ? 1 : 0) - puffer.card.puff) * ease;

      // The crab walks off with the cursor, and has to give it up for a command
      const spot = listing.cursor.x + 0.02;
      const near = Math.abs(crab.x - spot) < 0.04;
      if (terminal.busy) {
        crab.holding = false;
        errand = 'none';
      } else if (errand === 'fetch') {
        crab.goal = spot;
        if (near) {
          crab.holding = true;
          crab.goal = room.aspect * 0.7;
          errand = 'none';
        }
      }

      for (const each of removed) each.left -= dt;
      const back = removed.findIndex(({ left }) => left <= 0);
      if (back >= 0 && !terminal.busy && !tank.hunted) {
        const [each] = removed.splice(back, 1);
        terminal.type(`git restore ${files[each!.file].name}`, () => restore(each!));
      }
    },
  };
}
