// The app round the beach: who it is, which day, and what became of the message

import { text, type Baked, type Surface } from '@typegpu/kit';
import { d, std, tgpu, type TgpuBindGroup, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { BeachParts, Plan } from './beach.ts';
import { standing } from './sand.ts';
import { STACKED, type Thread } from './thread.ts';

const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
/** What the app says of the thread with so many waves to go. */
const WAVES = [
  'Gone with the tide',
  'Disappears with the next wave',
  'Disappears in 2 waves',
  'Disappears in 3 waves',
];
const ADVICE = 'Build a wall to save it';
const SAVED = 'Saved from the sea';
const TAKEN = 'Out for delivery';
/** The labels, in order: the header's, the reply's status in two forms, and one that a crab carries. */
const [NAME, SEEN, DAY, NOTICE, STATUS, KEPT, COURIER] = [0, 1, 2, 3, 4, 5, 6];
const LABELS = 7;
/** Seconds after a visitor's wave sets out until it has reached what it can, and to say so for. */
const SPARED = { after: 2.3, until: 5 };
const LENGTH = 36;
/** Picture height in pixels, and its width, that text sizes are given for. */
const TALL = 800;
const WIDE = 620;
/** The text's colour on dry sand, on wet sand and water, and behind it there. */
const INK = d.vec3f(0.085, 0.035, 0.03);
const PALE = d.vec3f(1, 0.9, 0.8);
const DARK = d.vec3f(0.03, 0.015, 0.016);

/** Text that is ink where the sand under it is dry, and pale where it is wet. */
export function createChrome(root: TgpuRoot, surface: Surface, baked: Baked, beach: BeachParts) {
  const font = text.font(root, baked);
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** The ends of the line of sand under each label, in the picture from 0 to 1, or the reply's own. */
  const lines = root.createUniform(d.arrayOf(d.vec4f, LABELS));
  /** How wet that sand is, eased, as the share of it that turns a label pale. */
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
      for (const i of std.range(0, 7)) {
        const at = std.mix(line.xy, line.zw, d.f32(i) / 6);
        const ground = beach.hit(beach.rayAt(at));
        const state = std.textureSampleLevel(standing.$.sand, smooth.$, beach.uvAt(ground), 0);
        wet += std.smoothstep(0.38, 0.52, state.y) / 7;
      }
      const tone = std.smoothstep(0.35, 0.6, wet);
      tones.$[gid.x] = std.mix(tones.$[gid.x], tone, 0.16);
    }),
  });

  const set = text.create(root, font, {
    capacity: LABELS,
    length: LENGTH,
    place: text.screen,
    label: 'chrome',
    shade: ({ label, color, distance, round, reach }) => {
      'use gpu';
      const spared = label === KEPT;
      const pale = std.select(toned.$[label], toned.$[STATUS], spared);
      // Only a reply that the sea has not touched is saved
      const alpha = color.w * std.select(d.f32(1), 1 - toned.$[KEPT], spared);
      const cover = std.saturate(distance + 0.5) * alpha;
      const behind = std.smoothstep(-reach, 0, round) * 0.6 * pale * alpha * (1 - cover);
      return d.vec4f(std.mix(INK, PALE, pale) * cover + DARK * behind, cover + behind);
    },
  });
  let day = 1;
  let waves = 3;
  let visited = false;
  let status = '';
  let shown = 0;
  /** Seconds since a visitor's last wave set out. */
  let since = Infinity;
  let courier = 0;
  /** How lately the count of waves changed, from 1 down to 0. */
  let ticked = 0;
  let unit = 1;
  let spot: readonly [number, number] = [0, 0];
  /** Whether the picture is narrow, and has no room for the whole header in one row. */
  let below = false;

  const color = (label: number, alpha: number) => {
    set.labels.patch({ [label]: { color: d.vec4f(1, 1, 1, alpha) } });
  };
  const put = (
    label: number,
    line: string,
    at: readonly [number, number],
    size: number,
    align: 'left' | 'center' | 'right',
  ) => {
    const [x, y, em] = [at[0] * unit, at[1] * unit, size * unit];
    const { width, height } = surface;
    set.labels.patch({ [label]: { position: d.vec3f(x, y, 0) } });
    const long = line.length * em * 0.5;
    const from = align === 'left' ? x : align === 'right' ? x - long : x - long / 2;
    // A header in one row turns pale all at once
    const across = label < NOTICE || (label === NOTICE && !below);
    const [start, stop] = across ? [0, 1] : [from / width, (from + long) / width];
    const middle = (across ? 40 * unit : y + em / 3) / height;
    lines.patch({ [label]: d.vec4f(start, middle, stop, middle) });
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
    put(NOTICE, visited ? ADVICE : WAVES[waves]!, [wide / 2, below ? 112 : 32], 38, 'center');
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
      for (const label of [NAME, DAY, NOTICE]) color(label, 0.95);
      color(SEEN, 0.8);
      header();
      put(STATUS, status, spot, 27, 'right');
      put(KEPT, SAVED, spot, 27, 'right');
      put(COURIER, TAKEN, spot, 30, 'center');
      const [left, right] = [middle[0] - half[0] * 0.8, middle[0] + half[0] * 0.8];
      const ends = [plan.pictureAt(left, middle[1]), plan.pictureAt(right, middle[1])] as const;
      lines.patch({ [KEPT]: d.vec4f(...ends[0], ...ends[1]) });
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

    /** Starts the next day, or the first. */
    dawn(first: boolean) {
      if (!first) day++;
      waves = 3;
      visited = false;
      since = Infinity;
      ticked = first ? 0 : 1;
      header();
      this.say('');
    },

    /** One wave fewer until everything is gone. */
    wave() {
      // After a visitor, only the wave that clears the beach is the story's
      waves = visited ? 0 : Math.max(0, waves - 1);
      visited = false;
      since = Infinity;
      ticked = 1;
      header();
      if (waves === 0) this.say('');
    },

    /** A visitor took over, whose waves are not counted. */
    visit() {
      visited = true;
      ticked = 1;
      header();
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
      const kept = since > SPARED.after && since < SPARED.until;
      shown = Math.min(1, Math.max(0, shown + dt * (kept ? -4 : 3)));
      color(STATUS, status ? Math.max(0, shown * 2 - 1) * 0.95 : 0);
      color(KEPT, kept ? 0.95 * Math.max(0, 1 - shown * 2) : 0);
      courier = Math.min(1, Math.max(0, courier + dt * (carrier ? 5 : -5)));
      color(COURIER, courier * 0.95);
      if (carrier) {
        const wide = surface.width / unit;
        const x = Math.min(Math.max((carrier[0] * surface.width) / unit, 130), wide - 130);
        put(COURIER, TAKEN, [x, (carrier[1] * surface.height) / unit + 84], 30, 'center');
      }
      if (ticked > 0) {
        ticked = Math.max(0, ticked - dt * 2.5);
        color(NOTICE, 0.95 * (1 - ticked));
      }
    },
  };
}

export type Chrome = ReturnType<typeof createChrome>;
