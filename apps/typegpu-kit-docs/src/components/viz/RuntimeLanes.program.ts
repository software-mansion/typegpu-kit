import { frames } from '@typegpu/kit';
import { seeded } from './svg.ts';

/** Milliseconds between two vsyncs at 120 Hz. */
export const VSYNC = 1000 / 120;

/** Where `useScene` runs the scene, as its `on` takes it. */
export type Placement = 'worker' | 'ui' | 'js';
export type Lane = 'js' | 'ui' | 'worker';
export const LANES: readonly Lane[] = ['js', 'ui', 'worker'];

/** A closure sent from a gesture, from the UI runtime to the scene's runtime. */
const HOP = 0.4;
/** A sent closure's own work. */
const CLOSURE = 0.3;
/** History duration in milliseconds. */
const KEEP = 1000;

export interface Block {
  readonly lane: Lane;
  /** The scene's frame, the app's own UI work or a sent closure. */
  readonly kind: 'scene' | 'app' | 'send';
  readonly start: number;
  readonly end: number;
  /** A scene frame's `dt` from `animate`, in seconds. */
  dt?: number;
  /** A scene frame that is the first to start after a sent closure ran. */
  reads?: boolean;
}

export interface Send {
  /** When the gesture sent it, on the UI runtime. */
  readonly at: number;
  readonly arrives: number;
  /** When it ran on the scene's runtime. */
  ran?: number;
  /** When the first frame after it started. */
  read?: number;
}

export interface Stats {
  /** Scene frames a second. */
  readonly hz: number;
  /** Vsyncs, each an app UI frame. */
  readonly shown: number;
  readonly dropped: number;
}

export interface Options {
  /** Default `'worker'`. */
  readonly on?: Placement;
  /** Simulated scene-frame duration in milliseconds. Default 3.7. */
  readonly frame?: number;
  /** The app's own UI work at each vsync, in milliseconds. Default 3. */
  readonly ui?: number;
}

export interface Program {
  readonly on: Placement;
  /** Milliseconds since it started. */
  readonly now: number;
  readonly blocks: readonly Block[];
  /** The vsyncs whose app UI frame was late. */
  readonly drops: readonly number[];
  readonly sends: readonly Send[];
  /** Read at each subsequent frame and vsync. */
  frame: number;
  ui: number;
  /** Queues a gesture closure from the UI runtime. */
  send(): void;
  /** Advances the model by `ms` milliseconds. */
  advance(ms: number): void;
  /** Over the last `ms` milliseconds. */
  stats(ms: number): Stats;
  destroy(): void;
}

export function createProgram(options: Options = {}): Program {
  const on = options.on ?? 'worker';
  const lane: Lane = on;
  const random = seeded(7);

  const blocks: Block[] = [];
  const drops: number[] = [];
  const sends: Send[] = [];
  /** When each lane is free again. */
  const free: Record<Lane, number> = { js: 0, ui: 0, worker: 0 };
  let now = 0;
  let vsync = 0;
  /** The vsync of the scene's last frame, and whether that frame started after it. */
  let framed = -1;
  let late = false;

  let wanted: ((milliseconds: number) => void) | undefined;
  let requests = 0;
  const schedule: frames.Schedule = {
    request(callback) {
      wanted = callback;
      return ++requests;
    },
    cancel(request) {
      if (request === requests) wanted = undefined;
    },
  };

  let current: Block | undefined;
  let seconds: number | undefined;
  const loop = {
    run(time: number) {
      if (current && seconds !== undefined) current.dt = time - seconds;
      seconds = time;
      return true;
    },
  };
  const animation = frames.animate(loop, { schedule });

  const program: Program = {
    on,
    get now() {
      return now;
    },
    blocks,
    drops,
    sends,
    frame: options.frame ?? 3.7,
    ui: options.ui ?? 3,

    send() {
      sends.push({ at: now, arrives: now + HOP });
    },

    advance(ms) {
      const until = now + ms;
      for (;;) {
        const at = vsync * VSYNC;
        const next = due();
        const arriving = sends.find((sent) => sent.ran === undefined && sent.arrives <= until);
        if (arriving && arriving.arrives <= Math.min(at, next)) {
          arrive(arriving);
          continue;
        }
        if (next < at && next <= until) {
          fire(next, at - VSYNC);
          continue;
        }
        if (at > until) break;
        tick(at);
        vsync += 1;
      }

      now = until;
      const old = now - KEEP;
      prune(blocks, (block) => block.end < old);
      prune(drops, (at) => at < old);
      prune(sends, (sent) => (sent.read ?? Infinity) < old);
    },

    stats(ms) {
      const from = now - ms;
      const within = (at: number) => at > from && at <= now;
      const scenes = blocks.filter((block) => block.kind === 'scene' && within(block.start));
      const span = Math.min(ms, now);

      return {
        hz: span > 0 ? scenes.length / (span / 1000) : 0,
        shown: Math.floor(now / VSYNC) - Math.floor(Math.max(from, 0) / VSYNC),
        dropped: drops.filter(within).length,
      };
    },

    destroy: () => animation.destroy(),
  };

  /** Schedules work no earlier than `at` and after pending work on the lane. */
  function job(where: Lane, kind: Block['kind'], at: number, ms: number) {
    const start = Math.max(at, free[where]);
    const block: Block = { lane: where, kind, start, end: start + ms };
    blocks.push(block);
    free[where] = block.end;
    return block;
  }

  /** Vary simulated frame duration, with occasional longer frames. */
  function cost() {
    const spike = random() < 0.03;
    const tail = lane === 'ui' ? 2 + random() * 0.8 : 1.3 + random() * 0.2;
    return program.frame * (spike ? tail : 0.92 + random() * 0.16);
  }

  /**
   * When the frame of the latest vsync starts off the UI runtime, as react-native-webgpu runs it:
   * at the vsync, or as soon as the frame that ran into it ends. The JS thread is React's too, so
   * there a late frame is followed by one that waits for its vsync.
   */
  function due() {
    const latest = (vsync - 1) * VSYNC;
    if (on === 'ui' || framed >= vsync - 1) return Infinity;
    if (on === 'js' && late && free.js > latest) return Infinity;
    return Math.max(latest, free[lane]);
  }

  /** Runs the frame `animate` asked for, on the scene's lane, from `at`. */
  function fire(at: number, vsyncAt: number) {
    const callback = wanted;
    if (!callback) return;
    wanted = undefined;

    const frame = job(lane, 'scene', at, cost());
    framed = Math.round(vsyncAt / VSYNC);
    late = frame.start > vsyncAt;
    for (const sent of sends) {
      if (sent.ran === undefined || sent.read !== undefined || sent.ran > frame.start) continue;
      sent.read = frame.start;
      frame.reads = true;
    }

    current = frame;
    callback(vsyncAt);
    current = undefined;
  }

  /** Runs the UI runtime's callbacks at a vsync. */
  function tick(at: number) {
    if (free.ui > at) {
      // Still busy from the last vsync: its callbacks wait, and the app shows no new frame
      drops.push(at);
      return;
    }
    const app = job('ui', 'app', at, program.ui);
    if (app.end > at + VSYNC) drops.push(at);
    if (on === 'ui') fire(app.end, at);
  }

  /**
   * A sent closure runs once the scene's runtime is free, after what was sent before it. A worker
   * between frames waits for the vsync, so the closure does too, and runs before the frame.
   */
  function arrive(sent: Send) {
    const waiting = on === 'worker' && free.worker <= sent.arrives;
    sent.ran = job(lane, 'send', waiting ? vsync * VSYNC : sent.arrives, CLOSURE).start;
  }

  return program;
}

function prune<T>(list: T[], old: (item: T) => boolean) {
  let first = 0;
  while (first < list.length && old(list[first])) first++;
  list.splice(0, first);
}
