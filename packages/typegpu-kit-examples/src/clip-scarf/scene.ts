import {
  ao,
  bloom,
  cameras,
  environment,
  finish,
  lighting,
  passes,
  readback,
  shading,
  skies,
  targets,
  text,
  tone,
  type Font,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAct } from './act.ts';
import { createSounds } from './audio.ts';
import { createCloth, DT } from './cloth.ts';
import { createPrints } from './designs.ts';
import { createDesk } from './desk.ts';
import { createFabric } from './fabric.ts';
import { createPage } from './page.ts';
import { State } from './pull.ts';
import { createRope } from './rope.ts';

const HDR = 'rgba16float';
const FOV = 0.27;
const PITCH = 1.06;
/** Seconds the silk runs before the first frame: until its corner shows, and in the hand. */
const PEEK = 0.15;
const WARM = 0.5;

export interface SceneOptions {
  readonly font: text.Baked;
}

/**
 * A clipboard that works like a magician's sleeve: pull on Paste and its history comes out as one
 * endless rope of knotted silks, simulated with XPBD. Undo sucks it all back in.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const aspect = () => surface.width / Math.max(surface.height, 1);
  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: HDR, sampled: true },
  });
  const early = targets.create(root, surface, {
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });

  const desk = createDesk(root, aspect());
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: 34,
    pitch: PITCH,
    fov: FOV,
    near: 12,
    far: 140,
    pitchRange: [0.5, 1.5],
    distanceRange: [8, 120],
  });
  const act = createAct(root, desk, view);
  /** Fits the desk to the picture: all its width, and at least the height of a 16:10 one. */
  const frameDesk = () => {
    const { half, aim } = desk.layout;
    const across = Math.min(aspect(), half > 5 ? 1.6 : 0.5);
    // Leans in on what should not have come out
    const { focus } = act;
    const [x, , z] = desk.mouth;
    const near = half > 5 ? [x + 3.3, z + 0.9] : [x + 1.85, z + 4];
    const closer = half > 5 ? 0.3 : 0.1;
    const to = (from: number, at: number) => from + (at - from) * focus;
    view.goal.distance = (half / (Math.tan(FOV / 2) * across)) * (1 - closer * focus);
    view.goal.target = [to(aim.x, near[0]!), 0, to(aim.z, near[1]!)];
    view.jump();
  };

  frameDesk();

  const font: Font = text.font(root, options.font);
  const prints = createPrints(root, font);
  const rope = createRope(root, desk, DT);
  const cloth = createCloth(root, rope, desk);
  const fabric = createFabric(root, rope, prints);
  const page = createPage(root, desk, prints, font);

  const sky = environment.create(root, { size: 128, settings: { intensity: 0.92 } });
  const studio = sky.add(skies.studio);
  const light = lighting.create(root, {
    settings: {
      sunDirection: [-0.42, 1, -0.36],
      sunColor: [1, 0.93, 0.82],
      sunIntensity: 0.95,
    },
    shading: { ambient: sky.ambient, sunShadow: shading.softSun(0.15, 20) },
    shadow: { size: 3072, extent: 25, reach: 22, format: 'depth32float' },
  });

  const prepass = passes.create(root, { camera: view, depth: early.depth, label: 'prepass' });
  const occlusion = ao.create(root, {
    camera: view,
    depth: early.depth,
    settings: { radius: 0.7, power: 1.9 },
  });
  const scene = passes
    .create(root, {
      camera: view,
      color: screen.color,
      depth: screen.depth,
      resolve: screen.hdr,
      shared: [occlusion, prints.sheets],
    })
    .pipe(light.inject())
    .pipe(sky.inject());
  prepass.add(page.paper, page.blocks, fabric.silk, fabric.knots);
  light.shadow.add(page.blocks, fabric.silk, fabric.knots);
  scene.add(page.blocks, fabric.silk, fabric.knots, page.paper, page.type, page.glove);

  const glow = bloom.create(root, {
    source: screen.hdr,
    settings: { threshold: 1.2, knee: 0.5 },
  });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.neutral,
    settings: { exposure: 0.92, glowIntensity: 0.1, vignette: 0.22 },
  });

  const sounds = createSounds();
  /** Where the rope's state holds what the page reads, in words. */
  const fields = {
    feed: d.memoryLayoutOf(State, (s) => s.feed).offset / 4,
    speed: d.memoryLayoutOf(State, (s) => s.speed).offset / 4,
    first: d.memoryLayoutOf(State, (s) => s.first).offset / 4,
    held: d.memoryLayoutOf(State, (s) => s.held).offset / 4,
    popped: d.memoryLayoutOf(State, (s) => s.popped).offset / 4,
    hold: d.memoryLayoutOf(State, (s) => s.hold.x).offset / 4,
    strain: d.memoryLayoutOf(State, (s) => s.strain).offset / 4,
  };
  const told = readback.create(root, rope.state, {
    hz: 240,
    size: d.memoryLayoutOf(State, (s) => s.knots).offset,
    bytes: true,
    decode: (bytes) => {
      const f = new Float32Array(bytes);
      const i = new Int32Array(bytes);
      const { hold } = fields;
      return {
        feed: f[fields.feed]!,
        speed: f[fields.speed]!,
        first: i[fields.first]!,
        held: i[fields.held]!,
        popped: i[fields.popped]!,
        hold: [f[hold]!, f[hold + 1]!, f[hold + 2]!] as const,
        strain: f[fields.strain]!,
      };
    },
  });

  const values = {
    /** Seconds a pull goes on by itself. */
    momentum: 0.45,
    gravity: 26,
    breeze: 0.6,
    sheen: 1,
    sound: true,
  };
  await root.compile();

  let warm = true;
  let time = 0;
  // The first card shows its print for a moment, below 0, before it empties
  const shown = desk.layout.cards.map((_, i) => (i === 0 ? -0.8 : 0));
  const tips: [number, number, number] = [0, 0, 0];

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      momentum: { label: 'momentum (s)', min: 0, max: 1.5, step: 0.05 },
      gravity: { min: 4, max: 60, step: 1 },
      breeze: { min: 0, max: 4, step: 0.1 },
      sheen: { min: 0, max: 2, step: 0.05 },
      sound: {},
    },
    write() {
      fabric.look.write({ sheen: values.sheen });
    },
    actions: { undo: act.undo },
    readouts: { pasted: () => act.out },
  };

  const pointing = {
    press(x, y) {
      sounds.wake();
      act.press(x, y);
    },
    drag(x, y, start) {
      sounds.wake();
      act.drag(x, y, start);
    },
    end() {
      // On touch, only a pointer that lifts may start the sound
      sounds.wake();
      act.end();
    },
  } satisfies Pointing;

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      if (desk.fit(aspect())) page.set();
      frameDesk();
      time += frame.dt;

      const latest = told.latest;
      if (latest) {
        act.tell(latest);
        sounds.follow(
          latest.speed,
          latest.popped,
          act.embarrassing(latest.popped),
          values.sound ? 0.8 : 0,
        );
      }
      const wish = act.update(frame.dt, warm);
      act.cards(shown, frame.dt);
      page.remark(act.remark);
      if (desk.flush()) page.place();
      const { ray, held, undo, start, ...rest } = wish;
      rope.hand.write({
        ...rest,
        held: held ? 1 : 0,
        undo: undo ? 1 : 0,
        origin: ray.origin,
        direction: ray.direction,
        mouth: desk.mouth,
        momentum: values.momentum,
        gravity: values.gravity,
        breeze: values.breeze,
        time,
      });

      const { ghost } = act;
      if (view.projectAt(ghost.at, tips)) {
        const size = Math.min(surface.width, surface.height) / 800;
        const blush = act.focus;
        // Its knees would knock if it had any
        const tremble = Math.sin(time * 71) * blush * size * 1.6;
        page.hand.write({
          at: d.vec2f(tips[0] * surface.width + tremble, tips[1] * surface.height),
          scale: size * 1.7,
          blush,
          shown: ghost.shown,
          closed: wish.held ? 1 : 0,
        });
      }

      const compute = frame.encoder.beginComputePass();
      if (warm) cloth.warm(compute, PEEK);
      if (start) cloth.pick(compute);
      if (warm) cloth.warm(compute, WARM);
      cloth.update(compute, frame.dt);
      fabric.weave(compute);
      compute.end();
      told.capture(frame);

      if (warm) sky.bake(frame, studio);
      prints.record(frame);
      warm = false;

      light.shadow.record(frame);
      prepass.record(frame);
      occlusion.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },

    destroy: () => sounds.destroy(),
  };
}
