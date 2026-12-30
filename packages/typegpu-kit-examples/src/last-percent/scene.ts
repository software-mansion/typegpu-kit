import {
  bloom,
  finish,
  mipmaps,
  post,
  targets,
  text,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { ExampleScene } from '../contract.ts';
import { createAtmosphere } from '../ocean/atmosphere.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { BOTTOM, clamp, elevationOf, exposureOf, smooth, sunAlong, sunlightOf, sunOf, TOP } from './day.ts';
import { createLife } from './life.ts';
import { createNumber } from './number.ts';
import { BATTERY, createRoom, INNER } from './room.ts';
import { createStory } from './story.ts';
import { createWorld } from './world.ts';

const HDR = 'rgba16float';
/** The picture inside the battery, in pixels, with a mip level for each halving down to its light. */
const PICTURE = { width: 1536, height: 640 };
const LEVELS = 10;
/** Metres above the sea of the eye inside. */
const EYE_HEIGHT = 60;
/** The room's camera: how far back it stands and how much it must see to each side and up. */
const CAMERA = { near: 9, far: 14.5, height: 1.72, target: 1.36, wide: 4.02, narrow: 3.42, tall: 2.45 };
/** Stops the camera's exposure adapts by a second, relative to what is left, and its most lag. */
const ADAPT = { brighten: 6, darken: 2.4, most: 2.1 };
/** Averages what the room is lit by, less the sun's disc, whose beam the room adds itself. */
const softened: mipmaps.Combine = (a, b, c, e) => {
  'use gpu';
  const most = d.vec4f(5);
  return (std.min(a, most) + std.min(b, most) + std.min(c, most) + std.min(e, most)) * 0.25;
};

const EMBER = [1, 0.13, 0.035] as const;

export interface Options {
  readonly font: text.Baked;
}

/** The battery icon as the sun: its charge is the time of day in a world that lights the room. */
export async function createScene(root: Scope, surface: Surface, options: Options) {
  const values = { charge: 62, 'low power': false, sound: true };
  const picture = targets.create(root, PICTURE, {
    world: { format: HDR, sampled: true, mips: LEVELS },
  });
  const screen = targets.create(root, surface, {
    hdr: { format: HDR, sampled: true },
    ldr: { format: 'rgba8unorm', sampled: true },
  });
  const atmosphere = createAtmosphere(root);
  const world = createWorld(root, { atmosphere, format: HDR });
  const blur = mipmaps.create(root, picture.world, { combine: softened });
  const number = createNumber(root, text.font(root, options.font));
  const { room, draw } = createRoom(root, {
    picture: picture.world,
    paintAt: number.paintAt,
    aspect: number.aspect,
    format: HDR,
  });
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.3, knee: 0.6 } });
  const final = finish.create(root, {
    format: 'rgba8unorm',
    source: screen.hdr,
    glow,
    tone: tone.neutral,
    settings: { vignette: 0.32, glowIntensity: 0.1 },
  });
  const smoothed = post.fxaa(root, { format: surface.format, source: screen.ldr });
  await root.compile();

  const audio = root.add(createAudio());
  const story = createStory((cue) => audio.cue(cue));
  const life = createLife();
  let baked = -1;
  let exposure = exposureOf(story.charge);
  let curtain = 0;
  let peek = 0;
  let birds = -1;
  let last = story.charge;
  /** The camera's place this frame, which the pointer is cast from. */
  const eye = [0, CAMERA.height, CAMERA.near] as [number, number, number];
  let pitch = 0;
  const lens = [1, 1] as [number, number];
  const look = { x: 0.5, y: 0.5, over: 0, drift: 0 };

  /** The room's point at depth `z` under the pointer. */
  const castTo = (x: number, y: number, z: number) => {
    const sx = (x * 2 - 1) * lens[0];
    const sy = (1 - y * 2) * lens[1];
    const down = sy * Math.sin(pitch) + Math.cos(pitch);
    const rise = sy * Math.cos(pitch) - Math.sin(pitch);
    const t = (eye[2] - z) / down;
    return [eye[0] + sx * t, eye[1] + rise * t] as const;
  };
  const alongAt = (x: number, y: number) => (castTo(x, y, 0)[0] - BATTERY.x) / (INNER.x * 2) + 0.5;
  const overBattery = (x: number, y: number) => {
    const [px, py] = castTo(x, y, 0.3);
    return Math.abs(px - BATTERY.x) < 2.4 && Math.abs(py - BATTERY.y) < 1.2;
  };
  const overPlug = (x: number, y: number) => {
    const [px, py] = castTo(x, y, story.plug[2]!);
    return px > story.plug[0]! - 0.5 && Math.abs(py - story.plug[1]!) < 0.75;
  };
  const lowPower = (on: boolean) => {
    if (on !== values['low power']) audio.cue('curtain');
    values['low power'] = on;
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      charge: { label: 'charge (%)', min: 1, max: 100, step: 1, live: true },
      'low power': { live: true },
      sound: {},
    },
    write(key) {
      if (key === 'charge') {
        story.grabSun(sunAlong(values.charge));
        story.drop();
      }
      if (key === 'low power') audio.cue('curtain');
    },
  };

  const scene: ExampleScene = {
    settings,
    pointing: {
      move(x, y) {
        look.x = x;
        look.y = y;
        look.over = 1;
      },
      leave() {
        look.over = 0;
      },
      press(x, y) {
        audio.wake();
        if (overPlug(x, y)) return;
        if (overBattery(x, y)) {
          story.grabSun(alongAt(x, y));
          story.drop();
        } else if (y < 0.45) lowPower(!values['low power']);
      },
      drag(x, y, start) {
        if (start) {
          audio.wake();
          const [px, py] = castTo(x, y, 0);
          if (overPlug(x, y)) story.grabPlug(px, py);
          else if (overBattery(x, y)) story.grabSun(alongAt(x, y));
        }
        const [px, py] = castTo(x, y, 0);
        story.drag(px, py, alongAt(x, y));
        look.x = x;
        look.y = y;
        look.over = 1;
      },
      end() {
        story.drop();
      },
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.1);
      const { time } = frame;
      story.update(dt);
      const { charge, since, empty, plug } = story;
      values.charge = Math.round(charge);
      life.update(time, dt, charge, since);
      audio.follow(values.sound, charge, since, empty);

      const goal = exposureOf(charge);
      exposure = clamp(goal + (exposure - goal) * Math.exp(-(goal > exposure ? ADAPT.brighten : ADAPT.darken) * dt), goal - ADAPT.most, goal + ADAPT.most);
      const gain = 2 ** exposure;
      curtain += ((values['low power'] ? 1 : 0) - curtain) * (1 - Math.exp(-3.2 * dt));
      const leaning = life.inside > 0 && (empty > 0.9 || story.coming) ? 1 : 0;
      peek += (leaning - peek) * (1 - Math.exp(-4 * dt));

      // The lamp comes on at dusk, and falters as the last per cent goes
      const falter =
        empty > 0.7 ? 0.62 + 0.38 * Math.sin(time * 23) * Math.sin(time * 7.1 + Math.sin(time * 3)) : 1;
      const lamp = smooth(10, 6.5, charge) * falter * smooth(1.4, 0.5, story.plugged ? since : 0);
      // The warning: a flock that takes off as the charge runs through 20%
      if (charge < 33 && last >= 33 && birds < 0) birds = 0;
      else if (birds >= 0) birds = birds > 5.6 || charge > 40 ? -1 : birds + dt;
      last = charge;
      world.world.write({
        exposure: gain,
        time,
        lamp,
        inside: life.inside,
        peek,
        curtain,
        kite: life.kite,
        swing: life.swing,
        birds,
      });
      world.joints.write(life.joints);

      const along = sunAlong(charge);
      const elevation = elevationOf(charge);
      const light = sunlightOf(elevation).map((channel) => channel * gain * (1 - curtain * 0.93));
      const height = (Math.tan(elevation) - BOTTOM) / (TOP - BOTTOM);
      const ember = smooth(9, 2, charge) * (0.3 + 0.2 * falter) * (story.plugged ? 0 : 1);
      const aspect = surface.width / surface.height;
      const upright = smooth(1.45, 0.55, aspect);
      eye[2] = CAMERA.near + (CAMERA.far - CAMERA.near) * upright;
      const half = Math.max(CAMERA.wide + (CAMERA.narrow - CAMERA.wide) * upright, CAMERA.tall * aspect);
      lens[0] = half / eye[2];
      lens[1] = lens[0] / aspect;
      look.drift += ((look.over ? look.x - 0.5 : Math.sin(time * 0.23) * 0.22) - look.drift) * (1 - Math.exp(-2.5 * dt));
      eye[0] = look.drift * 0.55;
      pitch = Math.atan((CAMERA.height - CAMERA.target) / eye[2]);
      const beam = 0.3;
      room.write({
        eye: d.vec3f(...eye),
        right: d.vec3f(1, 0, 0),
        up: d.vec3f(0, Math.cos(pitch), -Math.sin(pitch)),
        forward: d.vec3f(0, -Math.sin(pitch), -Math.cos(pitch)),
        lens: d.vec2f(...lens),
        plug: d.vec3f(plug[0]! + (story.plugged ? story.shove : 0), plug[1]!, plug[2]!),
        shove: story.shove,
        sun: d.vec2f(BATTERY.x + (along - 0.5) * 2 * INNER.x, BATTERY.y + (height - 0.5) * 2 * INNER.y),
        sunlight: d.vec3f(light[0]! * beam, light[1]! * beam, light[2]! * beam),
        charge: along,
        pipe: d.vec3f(
          light[0]! * 0.15 + EMBER[0] * ember,
          light[1]! * 0.15 + EMBER[1] * ember,
          light[2]! * 0.15 + EMBER[2] * ember,
        ),
        number: d.vec3f(-3.28, 3.86 + upright * 0.62, 1.4 + upright * 0.62),
        charging: story.plugged ? smooth(100, 92, charge) : 0,
        pixel: (2 * lens[0] * eye[2]) / surface.width,
        time,
      });

      if (charge !== baked) {
        const compute = frame.encoder.beginComputePass();
        atmosphere.place(d.vec3f(...sunOf(charge)), EYE_HEIGHT);
        atmosphere.bake(compute);
        compute.end();
        baked = charge;
      }
      number.record(frame, Math.round(charge));

      const inside = frame.encoder.beginRenderPass({ colorAttachments: { view: picture.world.view } });
      world.draw(inside);
      inside.end();
      blur.record(frame);

      const pass = frame.encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      draw(pass);
      pass.end();
      glow.record(frame);
      final.record(frame.encoder, screen.ldr);
      smoothed.record(frame.encoder, surface.view(frame));
    },
  };
  return scene;
}
