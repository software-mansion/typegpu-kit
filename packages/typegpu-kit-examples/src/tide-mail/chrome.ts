// The app round the beach: who it is, which day, and what became of the message

import { text, type Baked, type Surface } from '@typegpu/kit';
import { d, std, tgpu, type TgpuBindGroup, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { BeachParts, Plan } from './beach.ts';
import { standing } from './sand.ts';
import { STACKED, type Thread } from './thread.ts';

const DAYS = ['Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday', 'Monday'];
/** What the app says of the thread with so many waves to go. */
const WAVES = [
  'Gone with the tide',
  'Disappears with the next wave',
  'Disappears in 2 waves',
  'Disappears in 3 waves',
];
/** And to a visitor, for each way to touch the sand. */
const ADVICE = {
  write: 'Write back before the tide',
  wall: 'Build a wall to save it',
  dig: 'Dig the sea a way in',
};
export type Hand = keyof typeof ADVICE;
const SAVED = 'Saved from the sea';
const TAKEN = 'Out for delivery';
/** The labels, in order: the header's, the reply's status, the notice when it is saved, and the crab's. */
const [NAME, SEEN, DAY, NOTICE, STATUS, KEPT, COURIER] = [0, 1, 2, 3, 4, 5, 6];
const LABELS = 7;
/** Seconds after a visitor's wave sets out until it has reached what it can, and to say so for. */
const SPARED = { after: 1.9, until: 3.9 };
/** Seconds the last wave takes over the reply, which is gone only then. */
const CROSSING = 1.5;
const LENGTH = 36;
/** Picture height in pixels, and its width, that text sizes are given for. */
const TALL = 800;
const WIDE = 620;
/** The text's colour on dry sand, on wet sand and water, and behind it there. */
const INK = d.vec3f(0.085, 0.035, 0.03);
const PALE = d.vec3f(1, 0.9, 0.8);
const DARK = d.vec3f(0.03, 0.015, 0.016);

/** Text that is ink where the sand under it is dry, and pale where it is wet. */
export function createChrome(
  root: TgpuRoot,
  surface: Surface,
  baked: Baked,
  options: {
    readonly beach: BeachParts;
    /** The water's depth in y and speed in z and w. */
    readonly water: { readonly $: d.texture2d<d.F32> };
  },
) {
  const { beach, water } = options;
  const font = text.font(root, baked);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** The ends of the line of sand under each label, in the picture from 0 to 1. */
  const lines = root.createUniform(d.arrayOf(d.vec4f, LABELS));
  /** The reply's upper left and lower right corners there. */
  const reply = root.createUniform(d.vec4f);
  /** Whether to say that the reply was saved, and 1 as a wave sets out that may reach it. */
  const sparing = root.createUniform(d.vec2f);
  /** How pale each label is, eased; and for `KEPT`, whether the last wave reached the reply. */
  const tones = root.createMutable(d.arrayOf(d.f32, LABELS));
  const toned = tones.buffer.as('readonly');

  const gauge = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [LABELS],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const line = lines.$[gid.x];
      let wet = d.f32(0);
      let reached = d.f32(0);
      for (const i of std.range(0, 7)) {
        // Over the reply it goes up and down between the rows of letters
        const across = d.f32(i) / 6;
        const down = d.vec2f(across, d.f32(i % 3) / 2);
        const at = std.select(
          std.mix(line.xy, line.zw, across),
          std.mix(reply.$.xy, reply.$.zw, down),
          gid.x === KEPT,
        );
        const uv = beach.uvAt(beach.hit(beach.rayAt(at)));
        const state = std.textureSampleLevel(standing.$.sand, smooth.$, uv, 0);
        wet += std.smoothstep(0.22, 0.42, state.y) / 7;
        const flow = std.textureSampleLevel(water.$, smooth.$, uv, 0);
        reached += (std.step(0.0015, flow.y) * std.step(0.1, std.length(flow.zw))) / 7;
      }
      const old = tones.$[gid.x];
      if (gid.x === KEPT) {
        // A splash over the wall is forgiven
        tones.$[gid.x] = std.max(old, std.step(0.4, reached)) * (1 - sparing.$.y);
        return;
      }
      // A label turns with most of its sand, and not back and forth
      const tone = std.step(std.mix(d.f32(0.45), d.f32(0.3), old), wet);
      tones.$[gid.x] = std.mix(old, tone, 0.16);
    }),
  });

  const set = text.create(root, font, {
    capacity: LABELS,
    length: LENGTH,
    place: text.screen,
    label: 'chrome',
    shade: ({ label, color, distance, round, reach }) => {
      'use gpu';
      // Only a reply that the sea has not touched is saved, and takes the notice's place
      const saved = sparing.$.x * (1 - toned.$[KEPT]);
      const pale = std.select(toned.$[label], toned.$[NOTICE], label === KEPT);
      let alpha = d.f32(color.w);
      if (label === NOTICE) {
        alpha *= 1 - std.saturate(saved * 2);
      }
      if (label === KEPT) {
        alpha *= std.saturate(saved * 2 - 1);
      }
      const cover = std.saturate(distance + 0.5) * alpha;
      const behind = std.smoothstep(-reach, 0, round) * 0.8 * pale * alpha * (1 - cover);
      return d.vec4f(std.mix(INK, PALE, pale) * cover + DARK * behind, cover + behind);
    },
  });
  let day = 0;
  let waves = 3;
  /** What a visitor's hand does, while one plays. */
  let visitor: Hand | undefined;
  let status = '';
  let shown = 0;
  /** Seconds since a visitor's last wave set out. */
  let since = Infinity;
  let courier = 0;
  let kept = 0;
  /** Seconds until the last wave has crossed the reply. */
  let crossing = 0;
  /** How lately the count of waves changed, from 1 down to 0. */
  let ticked = 0;
  let unit = 1;
  let spot: readonly [number, number] = [0, 0];
  /** Whether the picture is narrow, and has no room for the whole header in one row. */
  let below = false;

  const color = (label: number, alpha: number) => {
    set.labels.patch({ [label]: { color: d.vec4f(1, 1, 1, alpha) } });
  };
  /** The line of sand under words centred at `x`, all in pixels. */
  const lineUnder = (x: number, y: number, em: number, words: string) => {
    const aside = (words.length * em) / 4;
    const row = (y + em / 3) / surface.height;
    return d.vec4f((x - aside) / surface.width, row, (x + aside) / surface.width, row);
  };
  const put = (
    label: number,
    line: string,
    at: readonly [number, number],
    size: number,
    align: 'left' | 'center' | 'right',
  ) => {
    const [x, y, em] = [at[0] * unit, at[1] * unit, size * unit];
    set.labels.patch({ [label]: { position: d.vec3f(x, y, 0) } });
    const aside = (line.length * em) / 4;
    const middle = align === 'left' ? x + aside : align === 'right' ? x - aside : x;
    const under = lineUnder(middle, y, em, line);
    lines.patch({ [label]: under });
    // The name turns pale with the line below it
    if (label === SEEN) lines.patch({ [NAME]: under });
    set.write(label, line, {
      em: em / surface.pixelRatio,
      align,
      baseline: 'cap',
      tracking: size < 24 ? 0 : -0.012,
    });
  };

  const header = () => {
    const wide = surface.width / unit;
    put(NAME, 'Mum', [34, 30], 32, 'left');
    put(SEEN, 'last seen at low tide', [34, 67], 19, 'left');
    put(DAY, DAYS[day % DAYS.length]!, [wide - 34, 30], 24, 'right');
    const notice = visitor ? ADVICE[visitor] : WAVES[waves]!;
    for (const [label, line] of [
      [NOTICE, notice],
      [KEPT, SAVED],
    ] as const) {
      put(label, line, [wide / 2, below ? 112 : 32], 38, 'center');
    }
  };

  return {
    drawing: set.drawing,

    /** Lays the text out for a picture's size and a thread's place in it. */
    fit(plan: Plan, thread: Thread) {
      unit = Math.min(surface.height / TALL, surface.width / WIDE);
      below = plan.aspect < STACKED;
      const { middle, half } = thread.mine;
      const [x, y] = plan.pictureAt(middle[0] + half[0] - 0.09, middle[1] - half[1] - 0.052);
      spot = [(x * surface.width) / unit, (y * surface.height) / unit];
      for (const label of [NAME, DAY, NOTICE, KEPT]) color(label, 0.95);
      color(SEEN, 0.8);
      ticked = 0;
      header();
      put(STATUS, status, spot, 27, 'right');
      put(COURIER, TAKEN, spot, 30, 'center');
      const upper = plan.pictureAt(middle[0] - half[0] * 0.8, middle[1] + half[1] * 0.6);
      const lower = plan.pictureAt(middle[0] + half[0] * 0.8, middle[1] - half[1] * 0.6);
      reply.write(d.vec4f(...upper, ...lower));
    },

    /** Feels how wet the sand under each label is. */
    gauge(pass: TgpuComputePass, sand: TgpuBindGroup<typeof standing.entries>) {
      pass.setPipeline(gauge);
      pass.setBindGroup(standing, sand);
      pass.dispatchWorkgroups(1);
    },

    /** The words under the reply. */
    say(words: string) {
      status = words;
      if (words) put(STATUS, words, spot, 27, 'right');
      shown = 0;
      color(STATUS, 0);
    },

    /** Starts a day, counted from the first. */
    dawn(next: number) {
      ticked = next === day ? 0 : 1;
      day = next;
      waves = 3;
      visitor = undefined;
      since = Infinity;
      header();
      crossing = 0;
      this.say('');
    },

    /** One wave fewer until everything is gone. */
    wave() {
      // After a visitor, only the wave that clears the beach is the story's
      waves = visitor ? 0 : Math.max(0, waves - 1);
      since = Infinity;
      if (waves === 0) {
        crossing = CROSSING;
        return;
      }
      ticked = 1;
      header();
    },

    /** A visitor took over, whose waves are not counted. */
    visit(hand: Hand) {
      visitor = hand;
      ticked = 1;
      header();
    },
    /** The visitor takes up another way to touch the sand. */
    advise(hand: Hand) {
      if (visitor && visitor !== hand) this.visit(hand);
    },
    /** A visitor's wave set out, which may spare the reply. */
    spare() {
      since = 0;
    },

    /**
     * Fades the words in as they change, and moves the courier's along with it, from its place in
     * the picture.
     */
    update(dt: number, carrier: readonly [number, number] | undefined) {
      since += dt;
      const spared = status !== '' && since > SPARED.after && since < SPARED.until;
      kept = Math.min(1, Math.max(0, kept + dt * (spared ? 4 : -4)));
      sparing.write(d.vec2f(kept, since < 0.5 ? 1 : 0));
      shown = Math.min(1, shown + dt * 3);
      color(STATUS, status ? shown * 0.95 : 0);
      if (crossing > 0) {
        crossing -= dt;
        if (crossing <= 0) {
          visitor = undefined;
          ticked = 1;
          header();
          this.say('');
        }
      }
      courier = Math.min(1, Math.max(0, courier + dt * (carrier && carrier[0] > 0 ? 5 : -5)));
      color(COURIER, courier * 0.95);
      if (carrier) {
        const wide = surface.width / unit;
        const x = Math.min(Math.max((carrier[0] * surface.width) / unit, 130), wide - 130);
        const y = (carrier[1] * surface.height) / unit + 84;
        set.labels.patch({ [COURIER]: { position: d.vec3f(x * unit, y * unit, 0) } });
        lines.patch({ [COURIER]: lineUnder(x * unit, y * unit, 30 * unit, TAKEN) });
      }
      if (ticked > 0) {
        ticked = Math.max(0, ticked - dt * 2.5);
        color(NOTICE, 0.95 * (1 - ticked));
      }
    },
  };
}

export type Chrome = ReturnType<typeof createChrome>;
