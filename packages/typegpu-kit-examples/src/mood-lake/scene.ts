import {
  bloom,
  cameras,
  clock,
  finish,
  lighting,
  passes,
  shading,
  targets,
  text,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createIslands, createTable, Groove } from './island.ts';
import { createSounds } from './audio.ts';
import { FOV, layoutFor, PITCH } from './layout.ts';
import { ink, SUN } from './light.ts';
import { BEHIND, createRain, DROPS, WIDE } from './rain.ts';
import { Face, FACES } from './relief.ts';
import { button, cloud as cloudShape, pointer, sunSign } from './shapes.ts';
import { createSky } from './sky.ts';
import { createSpray } from './spray.ts';
import { createStory } from './story.ts';
import { createSurface } from './surface.ts';
import { createToy, Stand } from './toys.ts';
import { createVillage } from './village.ts';
import { createWater, STEP } from './water.ts';

const HDR = 'rgba16float';
/** The cloud's belly above the table, and half its width. */
const CLOUD = { height: 1.3, size: 0.47 };

export interface SceneOptions {
  /** The title's font, as `text.font` takes it. */
  readonly font: text.Baked;
  /** Cells along each side of the square around a face. Default 576. */
  readonly cells?: number;
}

/** A mood picker whose faces are islands: a smile holds a lake, and a frown sheds it. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const { cells = 576 } = options;
  const values = { mood: 1, rain: 1, sun: 1, sound: true };

  let layout = layoutFor(surface.width / surface.height);
  const story = createStory(() => layout);
  const sounds = createSounds();
  const sim = clock.fixedStep({ step: STEP, maxSteps: 3 });
  const time = root.createUniform(d.f32);
  const faces = root.createUniform(d.arrayOf(Face, FACES));
  const groove = root.createUniform(Groove);
  const water = createWater(root, faces, cells);
  const rain = createRain(root, faces, water);
  const top = createSurface(water, faces, time);
  const village = createVillage(root, faces, water, time);
  const puffs = cloudShape(44, 80);
  const puff = cloudShape(18, 32);
  let falling = 0;
  const sky = createSky(root, { rain, faces, water, cloud: puffs, puff, falling: () => falling });

  const view = cameras.orbit(root, {
    size: surface,
    target: layout.target,
    distance: layout.distance,
    pitch: PITCH,
    fov: FOV,
    near: 1,
    far: 60,
    pitchRange: [0.5, 1.45],
    distanceRange: [2.5, 30],
  });
  const light = lighting.create(root, {
    shadow: { extent: 7, size: 2048, format: 'depth32float' },
    shading: { sunShadow: shading.softSun(0.13, 12) },
    settings: { sunDirection: [SUN.x, SUN.y, SUN.z] },
  });
  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: HDR, sampled: true },
  });
  const scene = passes
    .create(root, { color: screen.color, resolve: screen.hdr, depth: screen.depth, camera: view })
    .pipe(light.inject())
    .pipe(water.noise.inject());

  const knob = createToy(root, {
    label: 'knob',
    shape: button(),
    count: 1,
    stand: (_i) => {
      'use gpu';
      const bar = groove.$;
      return Stand({
        position: d.vec3f(bar.place.x + bar.at * bar.half, 0.0, bar.place.y),
        size: d.vec3f(0.125),
        forward: d.vec3f(0, 0, 1),
        up: d.vec3f(0, 1, 0),
        tint: d.vec3f(1),
      });
    },
  });
  const sign = (
    shape: Parameters<typeof createToy>[1]['shape'],
    side: number,
    size: number,
    tint: d.v3f,
  ) =>
    createToy(root, {
      label: 'sign',
      shape,
      count: 1,
      stand: (_i) => {
        'use gpu';
        const bar = groove.$;
        return Stand({
          position: d.vec3f(bar.place.x + side * (bar.half + 0.32), 0.03, bar.place.y),
          size: d.vec3f(size),
          forward: d.vec3f(0, 0.4, 1),
          up: d.vec3f(0, 1, 0.4),
          tint,
        });
      },
    });
  const signs = [
    sign(puff, -1, 0.13, d.vec3f(0.55, 0.68, 0.95)),
    sign(sunSign(), 1, 0.13, d.vec3f(1)),
  ];

  const spray = createSpray(root, { faces, water, clock: time });

  // The hand that shows the slider moves, while nobody else does
  const gesture = root.createUniform(d.vec4f);
  const hand = createToy(root, {
    label: 'hand',
    shape: pointer(),
    count: 1,
    stand: (_i) => {
      'use gpu';
      const at = gesture.$;
      return Stand({
        position: at.xyz,
        size: d.vec3f(0.24) * at.w,
        forward: d.vec3f(0, 0, 1),
        up: d.vec3f(0, 1, 0.5),
        tint: d.vec3f(1),
      });
    },
  });

  const sans = text.font(root, options.font);
  const title = text.create(root, sans, {
    capacity: 1,
    length: 24,
    // On the table, but leaning so that its stems stand upright in the picture
    place: (position, offset) => {
      'use gpu';
      const eye = cameras.current.$.position;
      const lean = ((position.x - eye.x) * eye.z) / std.dot(eye, eye);
      return cameras.toClip(position + d.vec3f(offset.x + offset.y * lean, 0, -offset.y));
    },
  });
  const plum = ink('#6b1236');

  const islands = createIslands(root, {
    water,
    faces,
    surface: top,
    clock: time,
    sky: sky.weather,
  });
  scene.add(
    islands,
    createTable({ water, faces, surface: top, groove, sky: sky.weather, clock: time }),
    ...village.drawings,
    knob,
    ...signs,
    hand,
    title.drawing,
    sky.rainbow,
    sky.feet,
    sky.drops,
    spray.drops,
    village.splashes,
    sky.cloud,
  );
  light.shadow.add(islands, ...village.drawings, knob, ...signs, hand);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1, knee: 0.4 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    settings: { glowIntensity: 0.1, vignette: 0.12 },
  });
  await root.compile();

  const lay = () => {
    layout = layoutFor(surface.width / surface.height);
    const { title: words, target, distance } = layout;
    title.write(0, words.text, {
      em: words.em,
      align: words.align,
      baseline: 'top',
      leading: 1.0,
      tracking: -0.02,
    });
    title.labels.patch({
      0: { position: [words.x, 0.004, words.z], color: [plum.x, plum.y, plum.z, 1] },
    });
    Object.assign(view.goal, { target: [...target], distance });
    view.jump();
  };
  lay();

  let started = false;
  const spot = [0, 0, 0];
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** Where the pointer meets the table, or the faces' middle height with `height`. */
  const tableAt = (x: number, y: number, height: number) => {
    view.rayAt(x, y, ray);
    return cameras.hitHeight(ray, height, spot) ? { x: spot[0]!, z: spot[2]! } : undefined;
  };

  /** Where the last drag was. */
  let grabbed = { x: 0, z: 0 };

  const slide = (x: number) => {
    const { x: middle, half } = layout.slider;
    story.feel((x - middle) / half);
    values.mood = story.wanted;
  };
  const near = (at: { x: number; z: number }) => {
    const { x, z, half } = layout.slider;
    return Math.abs(at.z - z) < 0.24 && Math.abs(at.x - x) < half + 0.25;
  };

  const pointing: Pointing = {
    move(x, y) {
      const at = tableAt(x, y, 0.3);
      if (!at) return;
      story.touch();
      Object.assign(story.pointer, at, { over: true });
    },
    leave() {
      story.pointer.over = false;
    },
    press(x, y) {
      story.touch();
      sounds.wake();
      const low = tableAt(x, y, 0);
      if (low && near(low)) {
        slide(low.x);
        return;
      }
      const at = tableAt(x, y, 0.3);
      const face = at ? story.faceAt(at.x, at.z) : -1;
      if (face >= 0 && face !== story.chosen()) {
        story.choose(face);
        sounds.knock();
      }
    },
    drag(x, y, start) {
      story.touch();
      if (start) sounds.wake();
      const low = tableAt(x, y, 0);
      if (start) story.pointer.sliding = low !== undefined && near(low);
      if (story.pointer.sliding) {
        if (low) slide(low.x);
        return;
      }
      const at = tableAt(x, y, 0.45);
      if (!at) return;
      const { dragged } = story.pointer;
      if (!start) {
        dragged[0] += at.x - grabbed.x;
        dragged[1] += at.z - grabbed.z;
      }
      grabbed = at;
      Object.assign(story.pointer, at, { held: true });
    },
    end() {
      // A phone allows sound from the end of a touch, not from its start
      sounds.wake();
      Object.assign(story.pointer, { held: false, sliding: false });
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      mood: { min: -1, max: 1, step: 0.01, live: true },
      rain: { min: 0, max: 2, step: 0.05 },
      sun: { label: 'drying sun', min: 0, max: 4, step: 0.1 },
      sound: {},
    },
    write(key) {
      if (key === 'mood') {
        story.touch();
        story.feel(values.mood);
      }
    },
  };

  let shown = story.wanted;
  let moved = 1;
  let arched = false;
  let poured = false;
  let sobbed = false;
  return {
    destroy: sounds.destroy,
    view,
    settings,
    pointing,
    frame(frame: Frame) {
      if (screen.fit()) lay();
      view.update(frame.dt);
      story.update(frame.dt, values.rain);
      values.mood = story.wanted;
      shown += (story.wanted - shown) * clock.ease(frame.dt, 9);

      // Land that moves pushes water about
      const star = story.people[story.chosen()]!;
      const slosh = frame.dt > 0 ? Math.abs(star.mood - moved) / frame.dt : 0;
      const rush = Math.max(slosh, star.spill, Math.max(...star.tears) * star.soaked * 0.4);
      moved = star.mood;
      sounds.update(story.cloud.pour * Math.min(values.rain, 1), Math.min(rush, 1), values.sound);
      if (star.spill > 0.5 && !poured) sounds.slide();
      poured = star.spill > 0.5 || (poured && star.spill > 0.1);
      if (story.sob > 0.5 && !sobbed) sounds.sob();
      sobbed = story.sob > 0.3;
      if (story.rainbow > 0 && !arched) sounds.chime();
      arched = story.rainbow > 0;

      spray.write(story.chosen(), star.spill > 0.02 || Math.max(...star.tears) > 0.2);

      const steps = sim.update(frame.dt);
      const { cloud } = story;
      faces.write(
        story.people.map((one) => ({
          place: d.vec2f(one.x, one.z),
          size: one.size,
          mood: one.mood,
          look: d.vec2f(...one.look),
          shut: one.shut,
          frown: one.frown,
          tears: d.vec2f(...one.tears),
          lift: one.lift,
          spill: one.spill,
        })),
      );
      const { slider } = layout;
      groove.write({ place: d.vec2f(slider.x, slider.z), half: slider.half, at: shown });
      const { hand: guide } = story;
      const away = 1 - guide.near;
      gesture.write(
        d.vec4f(
          slider.x + shown * slider.half + 0.03 + away * 0.25,
          0.16 + (1 - guide.grip) * 0.14,
          slider.z + 0.02 + away * 0.3,
          guide.shown < 0.02 ? 0 : guide.shown,
        ),
      );
      time.write(sim.time);
      const hang = CLOUD.height + Math.sin(story.time * 1.3) * 0.03;
      // The last drops land before the cloud is off
      const pour = Math.max((cloud.pour - 0.35) / 0.65, 0) * Math.min(values.rain, 1);
      falling = Math.ceil(pour * DROPS);
      rain.cloud.write({
        place: d.vec2f(cloud.x.value, cloud.z.value),
        radius: WIDE,
        pour,
        drop: 0.04 * Math.max(values.rain, 1),
        height: hang,
        time: sim.time,
        span: steps * STEP,
      });
      water.prepare(
        started ? story.awake() : [0, 1, 2],
        story.sun * values.sun,
        started ? steps : 0,
      );
      const swell = cloud.puff.value;
      const middle = layout.places[0]!;
      sky.weather.write({
        cloud: d.vec4f(cloud.x.value, hang, cloud.z.value - BEHIND, CLOUD.size),
        shape: d.vec4f(
          2 - swell,
          swell,
          std.clamp(-cloud.x.velocity * 0.05, -0.35, 0.35),
          cloud.dark,
        ),
        rainbow: d.vec4f(
          middle.x,
          middle.z - middle.size * 0.12,
          middle.size * 1.25,
          story.rainbow,
        ),
      });

      const pass = frame.encoder.beginComputePass();
      if (!started) {
        started = true;
        rain.fill.write({
          eyes: d.vec4f(0.47, 0.47, 0.47, 0),
          mouths: d.vec4f(0.385, 0, 0.385, 0),
        });
        rain.flood(pass);
        water.still(pass);
      }
      if (steps > 0 && falling > 0) rain.record(pass);
      for (let i = 0; i < steps; i++) {
        water.step(pass);
        village.step(pass);
      }
      pass.end();

      light.shadow.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
