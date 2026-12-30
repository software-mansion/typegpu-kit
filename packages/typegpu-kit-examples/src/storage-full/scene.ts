import { clock, passes, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { KINDS } from './files.ts';
import { createLook, RIM } from './look.ts';
import { COUNT, createPacking } from './packing.ts';
import { createStory, LAST, SWEEP, type Scene } from './story.ts';

const STEP = 1 / 60;
/** Steps before the first frame, which opens on a case already filling. */
const HEAD_START = 20;
/** Seconds a thrown file is drawn for, a little over its life. */
const FALL = 2.4;
/** How far a drag goes before it lifts a file, in world units. */
const LIFT = 0.03;
/** Room between the case and the screen's sides, as a share of its width. */
const FILLED = 0.93;
const INK = d.vec4f(0.07, 0.11, 0.22, 1);
const SOFT = d.vec4f(0.27, 0.35, 0.52, 1);
/** About where Other sits, so that looking there it looks out of the page. */
const ALONE = d.vec2f(0.44, 0.08);
const [TITLE, SHARE, STATUS, FREE] = [0, 1, 2, 3];

export interface SceneOptions {
  /** The font of the page's words. */
  readonly font: text.Baked;
}

/** Fewer decimals while the number runs, all of them for the last holes. */
const percent = (share: number) => {
  const value = Math.min(share * 100, 100);
  if (value >= 100) return '100%';
  if (value >= 99) return `${Math.min(value, 99.99).toFixed(2)}%`;
  return value >= 90 ? `${value.toFixed(1)}%` : `${value.toFixed(0)}%`;
};

const place = (x: number, y: number, color: d.v4f) => ({ position: d.vec3f(x, y, 0), color });

const headline = (scene: Scene, share: number) => {
  if (scene === 'alone') return 'Other cannot be deleted';
  if (scene === 'arrive') return 'Just one more photo';
  if (scene === 'press') return 'It will fit';
  if (scene === 'burst') return 'It did not fit';
  if (share < 0.25) return 'Storage available';
  return share >= 1 ? 'Storage full' : 'Storage almost full';
};

/** A settings page whose storage is a suitcase: files pack into its last gap, then one more comes. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { pace: 1, gloss: 1, sound: true };
  const audio = root.add(createAudio({ on: () => values.sound }));
  const sim = clock.fixedStep({ step: STEP });
  const packing = createPacking(root);
  const look = createLook(root, packing);
  const story = createStory({ pace: () => values.pace });
  const words = text.create(root, text.font(root, options.font), {
    capacity: 4,
    length: 40,
    place: text.screen,
  });
  const screen = passes.create(root, { color: surface });
  screen.add(look.drawing, words.drawing, look.air);
  const settled = [look.drawing, words.drawing];
  await root.compile();

  const page = {
    width: 0,
    height: 0,
    ratio: 1,
    half: d.vec2f(1.75, 0.74),
    centre: d.vec2f(),
    scale: 1,
    button: d.vec4f(),
  };
  const written: string[] = [];
  let share = 0;
  let held = false;
  /** Seconds left in which a thrown file may still fall. */
  let falling = 0;
  const shares = new Float32Array(KINDS.length);
  let pointer = d.vec2f(0, 0.3);
  let hovering = false;
  /** Where a drag began that has not lifted a file yet. */
  let from: d.v2f | undefined;
  let pressed = 0;
  let heard = 0;
  let creaked = 0;
  const sizes = { title: 1, share: 1, status: 1, free: 1 };

  const write = (label: number, value: string, em: number, align: 'left' | 'right' | 'center') => {
    const key = `${value} ${em.toFixed(1)}`;
    if (written[label] === key) return;
    written[label] = key;
    words.write(label, value, { em, align, baseline: 'middle', tracking: -0.02 });
  };

  const measure = (counts: ArrayLike<number>) => {
    const cells = Math.max(counts[COUNT.cells]!, 1);
    share = counts[COUNT.filled]! / cells;
    for (let k = 0; k < shares.length; k++) shares[k] = counts[COUNT.kinds + k]! / cells;
    held = counts[COUNT.held]! > 0;
    // A file squeezed out over the wall falls too
    if (counts[COUNT.thrown]! > 0) falling = Math.max(falling, 0.2);
  };

  /** Lays the page out for the surface's size: words and bar above, the case filling the rest. */
  const layout = () => {
    const { width, height } = surface;
    const ratio = surface.pixelRatio ?? 1;
    if (page.width === width && page.height === height && page.ratio === ratio) return;
    const tall = height > width * 1.1;
    const u = tall ? Math.min(width / 390, height / 700) : Math.min(width / 1280, height / 800);
    const edge = (tall ? 20 : 46) * u;
    const head = (tall ? 228 : 176) * u;
    page.half = tall ? d.vec2f(0.92, 1.42) : d.vec2f(1.75, 0.74);
    const { half } = page;
    const room = height - head - (tall ? 24 : 26) * u;
    const lip = RIM + 0.02;
    page.scale = Math.min(
      (width * FILLED) / (2 * (half.x + lip)),
      room / (2 * (half.y + lip) + 0.16),
    );
    page.centre = d.vec2f(width / 2, head + room / 2 + 0.07 * page.scale);
    Object.assign(page, { width, height, ratio });

    sizes.title = ((tall ? 27 : 44) * u) / ratio;
    sizes.share = ((tall ? 68 : 104) * u) / ratio;
    sizes.status = ((tall ? 15 : 20) * u) / ratio;
    sizes.free = ((tall ? 14 : 17) * u) / ratio;
    const pill = tall
      ? d.vec4f(width - edge - 59 * u, 151 * u, 59 * u, 17 * u)
      : d.vec4f(edge + 82 * u, 100 * u, 82 * u, 20 * u);
    page.button = pill;
    const barY = (tall ? 188 : 143) * u;
    words.labels.patch({
      [TITLE]: place(edge, (tall ? 42 : 48) * u, INK),
      [SHARE]: place(tall ? edge : width - edge, (tall ? 108 : 72) * u, INK),
      [STATUS]: place(tall ? edge : edge + 184 * u, (tall ? 157 : 100) * u, SOFT),
      [FREE]: place(pill.x, pill.y, d.vec4f(1)),
    });
    written.length = 0;
    // A new shape leaves files outside the case
    falling = FALL;
    look.view.patch({
      size: d.vec2f(width, height),
      scale: page.scale,
      centre: page.centre,
      bar: d.vec4f(width / 2, barY, width / 2 - edge, (tall ? 8 : 9) * u),
      button: pill,
    });
    packing.fit(
      half,
      d.vec2f(-page.centre.x / page.scale, -page.centre.y / page.scale),
      d.vec2f((width - page.centre.x) / page.scale, (height - page.centre.y) / page.scale),
    );
  };

  const worldAt = (x: number, y: number) =>
    d.vec2f(
      (x * surface.width - page.centre.x) / page.scale,
      (y * surface.height - page.centre.y) / page.scale,
    );
  const onButton = (x: number, y: number) =>
    Math.abs(x * surface.width - page.button.x) < page.button.z * 1.1 &&
    Math.abs(y * surface.height - page.button.y) < page.button.w * 1.4;

  const bag = () => ({ half: page.half, corner: 0.3, bulge: story.state.bulge });

  const pointing: Pointing = {
    move(x, y) {
      pointer = worldAt(x, y);
      hovering = true;
    },
    leave() {
      hovering = false;
    },
    press(x, y) {
      falling = FALL;
      audio.wake();
      if (onButton(x, y)) {
        pressed = 1;
        story.tidy(share);
        return;
      }
      const point = worldAt(x, y);
      const { half } = page;
      if (Math.abs(point.x) < half.x && Math.abs(point.y) < half.y) story.add(point, share);
    },
    drag(x, y, start) {
      falling = FALL;
      const point = worldAt(x, y);
      pointer = point;
      if (start) audio.wake();
      // A tap starts as a drag that goes nowhere, and lifts nothing
      if (start) from = point;
      else if (from && Math.hypot(point.x - from.x, point.y - from.y) > LIFT) {
        story.grab(from);
        from = undefined;
      }
      if (story.holding) story.carry(point);
    },
    end() {
      from = undefined;
      story.drop();
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      pace: { label: 'packing speed', min: 0.3, max: 2, step: 0.05 },
      gloss: { min: 0, max: 1.5, step: 0.05 },
      sound: {},
    },
    readouts: { 'filled (measured)': () => percent(share) },
  };

  layout();
  packing.step.patch({
    bag: bag(),
    dt: STEP,
    last: d.vec3f(LAST.x, LAST.y, story.state.last),
    gap: 0.08,
    growth: 2,
    births: story.state.births,
  });
  const opening = root.createCommandEncoder();
  const packs = opening.beginComputePass();
  for (let i = 0; i < HEAD_START; i++) packing.advance(packs);
  packs.end();
  opening.submit();
  measure(await packing.tally.read());

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      layout();
      const { state } = story;
      const steps = sim.update(frame.dt);
      const counts = packing.counts.take();
      if (counts) measure(counts);

      const runs = Math.min(steps, 2);
      const before = story.scene;
      if (runs > 0) story.update(runs * STEP, share, held);
      if (story.scene !== before) {
        if (story.scene === 'full' && before === 'last') audio.done();
        if (story.scene === 'burst') audio.burst();
      }
      if (story.scene === 'fill' && state.births > 0 && share - heard > 0.0015) audio.pop(share);
      if (story.scene === 'press' && sim.time - creaked > 0.13) {
        creaked = sim.time;
        audio.creak(state.over);
      }
      heard = share;
      if (runs > 0) {
        story.take();
        packing.step.patch({
          bag: bag(),
          hand: state.hand,
          time: sim.time,
          dt: STEP,
          last: d.vec3f(LAST.x, LAST.y, state.last),
          gap: state.gap,
          swell: state.swell,
          growth: values.pace,
          order: state.order,
          sweep: state.sweep,
          births: state.births,
        });
        const compute = frame.encoder.beginComputePass();
        // An order belongs to one step
        const once = state.order !== 0 || state.sweep !== SWEEP.none;
        for (let i = 0; i < (once ? 1 : runs); i++) packing.advance(compute);
        packing.tiles.list(compute);
        compute.end();
        packing.capture(frame);
      }

      falling = story.holding || state.sweep !== SWEEP.none ? FALL : falling - frame.dt;
      if (runs > 0) state.sweep = SWEEP.none;
      pressed *= Math.exp(-frame.dt * 7);
      const time = sim.time;
      const wander = d.vec2f(Math.sin(time * 1.3) * 1.2, Math.sin(time * 0.9 + 1) * 0.6);
      let gaze = story.scene === 'arrive' || story.scene === 'press' ? state.hand : wander;
      if (story.waiting) gaze = d.vec2f(LAST.x, LAST.y);
      // The one left looks at us
      if (story.scene === 'alone') gaze = ALONE;
      if (hovering || story.holding) gaze = pointer;
      const { shake } = state;
      const { scene } = story;
      const full = scene === 'full' && share > 0.995 && !story.freeing;
      const shown = full || (scene === 'arrive' && share > 0.98) || state.over > 0.01 ? 1 : share;
      // Past full, the bar has no room left to show
      const stretch = shown === 1 && share > 0.5 ? 1 / share : 1;
      const part = (k: number) =>
        d.vec4f(shares[k]!, shares[k + 1]!, shares[k + 2]!, shares[k + 3]!).mul(stretch);
      look.view.patch({
        pressed,
        gaze,
        open: state.open,
        awe: state.awe,
        spot: state.spot,
        flash: state.kick,
        gloss: values.gloss,
        tilt: Math.sin(time * 71) * 0.006 * shake,
        shake: d.vec2f(Math.sin(time * 83) * 0.012 * shake, Math.sin(time * 97) * 0.01 * shake),
        shares: [part(0), part(4)],
      });

      // As it bursts, the page is as late as the counts to notice
      if (scene !== 'burst' || share < 0.5) {
        write(TITLE, headline(scene, shown), sizes.title, 'left');
        const past = state.over > 0.03;
        const number = past ? `${(100 + state.over * 13).toFixed(0)}%` : percent(shown);
        const tall = page.height > page.width * 1.1;
        write(SHARE, number, sizes.share * (1 + state.kick * 0.22), tall ? 'left' : 'right');
        write(STATUS, state.status, sizes.status, 'left');
      }
      write(FREE, 'Free up space', sizes.free, 'center');

      // Nothing is in the air in most frames
      const airborne = story.holding || !['fill', 'full'].includes(story.scene);
      screen.record(frame, airborne || falling > 0 ? {} : { drawings: settled });
    },
  };
}
