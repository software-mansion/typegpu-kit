// What happens when nobody is watching, and what the commands do: the listing fills with water, a
// sardine is removed, the puffer is unzipped, the crab walks off with the cursor, and `ls` puts
// everything back

import type { Audio } from './audio.ts';
import type { Flecks } from './flecks.ts';
import type { Listing } from './listing.ts';
import type { Tank } from './tank.ts';
import { SARDINE, type FileKey, type Terminal } from './terminal.ts';

/** Seconds of the idle story, and where it goes on after a visitor has left. */
const RESUME = { after: 9, at: 8.5 };
const RESTORED = 13;

/** When each file's swimmers leave the listing. */
const LEAVING: readonly (readonly [number, FileKey])[] = [
  [0.2, 'tuna'],
  [0.75, 'sardines'],
  [1.15, 'koi'],
  [1.45, 'puffer'],
  [1.7, 'clown'],
  [1.95, 'turtle'],
  [2.3, 'angel'],
  [2.6, 'env'],
];

/** What the shell says to a file nothing in the tank can swallow. */
const REFUSALS: Partial<Record<FileKey, string>> = {
  kelp: 'rm: kelp/: is a directory, and rooted',
  tuna: 'rm: tuna.mov: too big to swallow',
  turtle: 'rm: turtle.sh: shell is in use',
  crab: 'rm: crab.rs: still borrowed',
};

export function createStory(parts: {
  terminal: Terminal;
  listing: Listing;
  tank: Tank;
  flecks: Flecks;
  audio: Audio;
  room: { aspect: number };
}) {
  const { terminal, listing, tank, flecks, audio, room } = parts;
  const { files } = terminal;
  const { crab } = tank;
  const puffer = tank.swimmers.find(({ file }) => file === 'puffer')!;
  let clock = 0;
  let quiet = Infinity;
  let wake = 0;
  let draining = false;
  let puffed = 0;
  let answered = 0;
  const removed: { file: FileKey; left: number; size: number }[] = [];

  const begin = () => {
    clock = 0;
    wake = 0;
    draining = false;
    puffed = 0;
    removed.length = 0;
    terminal.reset();
    listing.reset();
    flecks.clear();
    tank.reset(rowOf);
  };

  const order = Object.keys(files) as FileKey[];
  /** Where a file's name stands in the flat listing. */
  const rowOf = (file: FileKey) => ({
    x: -room.aspect + Math.min(1.75, room.aspect),
    y: 0.965 - ((order.indexOf(file) + 2.5) * 1.93) / 13,
  });

  /** Lets everyone out, for a visitor who doesn't wait. */
  const fill = () => {
    if (draining || clock < 3) {
      draining = false;
      for (const [, file] of LEAVING) tank.release(file);
      clock = Math.max(clock, 3);
      if (!crab.holding) crab.goal = room.aspect * 0.45;
    }
  };

  const remove = (file: FileKey) => {
    const refusal = REFUSALS[file];
    if (refusal) {
      terminal.answer = refusal;
      answered = 3.5;
      if (file === 'turtle' || file === 'tuna') {
        const { x, y } = tank.swimmers.find((each) => each.file === file)!.place;
        for (let i = 0; i < 5; i++) flecks.bubble(x, y, 0.3);
      }
      return;
    }
    const prey = tank.swimmers
      .filter((each) => each.file === file && !each.eaten && each.out)
      .at(-1);
    if (prey) tank.chase(prey);
  };

  tank.events.meal = ({ prey, hunter }) => {
    const { file } = prey;
    const size = file === 'sardines' ? SARDINE : files[file].size;
    files[file].size -= file === 'sardines' ? SARDINE : 0;
    if (file !== 'sardines' || files[file].size <= 0) files[file].present = false;
    files.tuna.size += size;
    removed.push({ file, left: RESTORED, size });
    const { x, y, z } = tank.mouthOf(hunter);
    for (let i = 0; i < 9; i++) flecks.bubble(x, y, z - 0.05);
    flecks.announce(`+${size}M`, hunter.place.x, Math.min(0.72, y + hunter.card.size * 0.72), 0.05);
    audio.gulp();
  };

  const command = (file: FileKey) => {
    const school = tank.school.filter((each) => !each.eaten).at(-1);
    const name = file === 'sardines' && school ? `sardines/${school.kind.name}` : files[file].name;
    terminal.answer = '';
    terminal.type(`rm ${name}`, () => remove(file));
  };

  /** Runs each step of the idle story as its time comes. */
  const steps: readonly (readonly [number, () => void])[] = [
    ...LEAVING.map(([at, file]) => [at, () => tank.release(file)] as const),
    [1.6, () => (crab.goal = room.aspect * 0.5)],
    [3.3, () => command('sardines')],
    [6.2, () => (crab.goal = -room.aspect * 0.05)],
    [10, () => terminal.type('unzip puffer.zip', () => (puffed = 4))],
    [14, () => (crab.goal = listing.cursor.x + 0.02)],
    [16.6, () => (crab.goal = room.aspect * 0.72)],
    [20, () => (crab.goal = listing.cursor.x + 0.02)],
    [
      22.4,
      () =>
        terminal.type('ls -la', () => {
          draining = true;
        }),
    ],
  ];

  return {
    begin,
    get wake() {
      return wake * wake * (3 - 2 * wake);
    },
    /** Someone touched the glass. */
    visit() {
      if (quiet > RESUME.after) fill();
      quiet = 0;
    },
    remove: command,
    unzip() {
      puffed = 4;
    },
    relist() {
      terminal.type('ls -la', () => {
        draining = true;
      });
    },

    update(dt: number) {
      const before = clock;
      const idle = quiet > RESUME.after;
      quiet += dt;
      if (idle || clock < 3) clock += dt;
      else clock = Math.min(RESUME.at, clock + dt);
      if (idle) for (const [at, run] of steps) if (before < at && clock >= at) run();

      wake = Math.min(1, Math.max(0, wake + (draining ? -dt / 1.1 : clock > 0.2 ? dt / 1.5 : 0)));
      if (draining && wake === 0) begin();
      if (terminal.update(dt)) audio.key();
      if (answered > 0) {
        answered -= dt;
        if (answered <= 0) terminal.answer = '';
      }

      puffed = Math.max(0, puffed - dt);
      const ease = 1 - Math.exp(-dt * (puffed > 0 ? 7 : 2.2));
      puffer.card.puff += ((puffed > 0 ? 1 : 0) - puffer.card.puff) * ease;

      // The crab picks the cursor up as it reaches it, and lets it go to a command
      const near = Math.abs(crab.x - listing.cursor.x) < 0.05;
      if (idle && clock > 14.2 && clock < 16.7 && near) crab.holding = true;
      if (terminal.busy || (clock > 20 && near) || clock < 14) crab.holding = false;

      for (let i = removed.length - 1; i >= 0; i--) {
        const each = removed[i]!;
        each.left -= dt;
        if (each.left > 0 || tank.hunting) continue;
        removed.splice(i, 1);
        files[each.file].present = true;
        if (each.file === 'sardines') files.sardines.size += SARDINE;
        files.tuna.size -= each.size;
        tank.restore(each.file);
      }
    },
  };
}
