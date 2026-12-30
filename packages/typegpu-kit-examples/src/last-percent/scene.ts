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
import { perlin2d } from '@typegpu/noise';
import { d, std } from 'typegpu';
import type { ExampleScene } from '../contract.ts';
import { createAtmosphere } from '../ocean/atmosphere.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { BOTTOM, clamp, elevationOf, exposureOf, smooth, sunAlong, sunOf, TOP } from './day.ts';
import { createFlock, GATHER, HELD } from './flock.ts';
import { EYE_HEIGHT } from './inside.ts';
import { createLife } from './life.ts';
import { createNumber } from './number.ts';
import { createRoom, WALL } from './room.ts';
import { BATTERY, INNER } from './shapes.ts';
import { BREATH, createStory, LAMP_OUT, START } from './story.ts';
import { createWorld } from './world.ts';

const HDR = 'rgba16float';
/** The picture inside the battery, in pixels, with mip levels down to the few texels that light the room. */
const PICTURE = { width: 1920, height: 768 };
const LEVELS = 8;
/** The room's camera: how far back it stands and how much it must see to each side and up. */
const CAMERA = {
  near: 9,
  far: 14.5,
  height: 1.72,
  target: 1.36,
  wide: 4.02,
  narrow: 2.92,
  tall: 2.45,
};
/** Closer shots: the middle and half the width of what they show, on the battery's plane. */
const WINDOW_SHOT = { x: 0.5, y: 0.94, half: 1.2, upright: 1 };
const PLUG_SHOT = { x: 1.34, y: 1.06, half: 1.78, upright: 1.5 };
/** Seconds the first frame still shows the birds' word. */
const OPENING = 0.7;
/** Seconds after a press or a drag before the camera goes on without it. */
const REST = 2.5;
/** Stops the camera's exposure adapts by a second, relative to what is left, and its most lag. */
const ADAPT = { brighten: 6, darken: 2.4, most: 1.7 };
/** Averages what the room is lit by, less the sun's disc, whose beam the room adds itself. */
const softened: mipmaps.Combine = (a, b, c, e) => {
  'use gpu';
  const most = d.vec4f(5);
  return (std.min(a, most) + std.min(b, most) + std.min(c, most) + std.min(e, most)) * 0.25;
};

/** The number's paint, linear, and how much it glows by night: idle, charging, saving, running out. */
const PAINT = {
  white: [0.93, 0.9, 0.84, 0.05],
  charging: [0.03, 0.62, 0.12, 0.5],
  saving: [1, 0.6, 0.04, 0.3],
  empty: [0.86, 0.03, 0.02, 0.9],
} as const;
const EMBER = [1, 0.13, 0.035] as const;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;

export interface Options {
  readonly font: text.Baked;
}

/** The battery icon as the sun: its charge is the time of day in a world that lights the room. */
export async function createScene(root: Scope, surface: Surface, options: Options) {
  const values = { charge: START, 'low power': false, sound: true };
  const picture = targets.create(root, PICTURE, {
    world: { format: HDR, sampled: true, mips: LEVELS },
  });
  const screen = targets.create(root, surface, {
    hdr: { format: HDR, sampled: true },
    ldr: { format: 'rgba8unorm', sampled: true },
  });
  const atmosphere = createAtmosphere(root);
  const noise = perlin2d.staticCache({ root, size: d.vec2u(64, 64) }).inject();
  const world = createWorld(root, { atmosphere, noise, format: HDR });
  const blur = mipmaps.create(root, picture.world, { combine: softened });
  const number = createNumber(root, text.font(root, options.font));
  const { room, draw } = createRoom(root, {
    picture: picture.world,
    texels: PICTURE.width,
    last: LEVELS - 1,
    paintAt: number.paintAt,
    aspect: number.aspect,
    sunlight: () => {
      'use gpu';
      return atmosphere.sunTransmittanceAt(EYE_HEIGHT);
    },
    noise,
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
  let silent = true;
  const story = createStory((cue) => silent || audio.cue(cue));
  const life = createLife();
  const flock = createFlock();
  let clock = 0;
  // The evening before the first frame, so the loop closes on it
  for (let k = 0; k < 60 * 60; k++) {
    if (story.charge <= START && story.flight >= GATHER + HELD - OPENING) break;
    clock += 1 / 60;
    story.update(1 / 60);
    life.update(clock, 1 / 60, story.charge, story.since);
  }
  silent = false;
  let baked = -1;
  let exposure = exposureOf(story.charge);
  let curtain = 0;
  let peek = 0;
  /** How far the camera is into each closer shot, and the number's colour now. */
  let atWindow = 0;
  let atPlug = 0;
  const paint = [...PAINT.empty] as [number, number, number, number];
  /** The camera's place this frame, which the pointer is cast from. */
  const eye = [0, CAMERA.height, CAMERA.near] as [number, number, number];
  /** The number's corner on the wall, and its height. */
  const sign = [-3.28, 3.86, 1.4] as [number, number, number];
  let pitch = 0;
  const lens = [1, 1] as [number, number];
  const look = { x: 0.5, y: 0.5, over: 0, drift: 0, rested: REST };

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
  const overNumber = (x: number, y: number) => {
    const [px, py] = castTo(x, y, WALL);
    const [left, top, size] = sign;
    return px > left - 0.2 && px < left + size * 2.6 && py < top + 0.2 && py > top - size;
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
        look.rested = 0;
        if (overPlug(x, y)) return;
        if (overBattery(x, y)) {
          story.grabSun(alongAt(x, y));
          story.drop();
        } else if (overNumber(x, y)) lowPower(!values['low power']);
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
        look.rested = 0;
      },
      end() {
        look.over = 0;
        story.drop();
      },
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.1);
      clock += dt;
      const time = clock;
      look.rested += dt;
      story.update(dt);
      const { charge, since, empty, plug, approach } = story;
      values.charge = Math.round(charge);
      life.update(time, dt, charge, since);
      audio.follow(values.sound, charge, since, empty);

      const goal = exposureOf(charge);
      exposure = clamp(
        goal +
          (exposure - goal) * Math.exp(-(goal > exposure ? ADAPT.brighten : ADAPT.darken) * dt),
        goal - ADAPT.most,
        goal + ADAPT.most,
      );
      const gain = 2 ** exposure;
      curtain += ((values['low power'] ? 1 : 0) - curtain) * (1 - Math.exp(-3.2 * dt));
      const leaning = life.inside > 0 && (empty > 1.1 || story.coming || since < 1) ? 1 : 0;
      peek += (leaning - peek) * (1 - Math.exp(-5 * dt));

      // The lamp comes on at dusk, falters on the last per cent, and is out as the plug goes home
      const falter =
        empty > 0.7
          ? 0.7 + 0.3 * Math.sin(time * 23) * Math.sin(time * 7.1 + Math.sin(time * 3))
          : 1;
      const lamp =
        smooth(10, 6.5, charge) *
        falter *
        (1 - smooth(LAMP_OUT - 0.06, LAMP_OUT + 0.06, approach)) *
        (story.plugged ? smooth(0.22, 0.3, since) : 1);
      flock.update(time, story.flight);
      world.world.write({
        exposure: gain,
        time,
        lamp,
        inside: life.inside,
        peek,
        wave:
          peek *
          smooth(1, 1.5, empty + (story.held ? 1 : 0)) *
          smooth(BREATH + 0.1, BREATH - 0.35, empty),
        curtain,
        kite: life.kite,
        swing: life.swing,
        formed: flock.formed,
        flock: d.vec4f(...flock.box),
      });
      world.joints.write(life.joints);
      if (flock.formed >= 0) world.birds.write(flock.birds);

      const along = sunAlong(charge);
      const elevation = elevationOf(charge);
      const height = (Math.tan(elevation) - BOTTOM) / (TOP - BOTTOM);
      const ember = smooth(9, 2, charge) * (0.3 + 0.2 * falter) * (story.plugged ? 0 : 1);
      const state = story.plugged
        ? PAINT.charging
        : values['low power']
          ? PAINT.saving
          : charge < 20.5
            ? PAINT.empty
            : PAINT.white;
      // The plug brings a glimmer of light of its own to a dark room
      const nearing = story.held === 'plug' ? 0.35 * smooth(12, 4, charge) : approach;
      const alarm = story.plugged
        ? 0
        : smooth(0.1, 0.8, empty) * (0.5 + 0.5 * Math.cos(empty * 4.2)) * (1 - 0.6 * approach);
      const night = 0.06 + 0.94 * smooth(5, 9, exposure);
      const pulse = charge < 1.5 && !story.plugged ? 0.75 + 0.25 * Math.cos(empty * 4.2) : 1;
      for (let i = 0; i < 4; i++) paint[i]! += (state[i]! - paint[i]!) * (1 - Math.exp(-7 * dt));
      const aspect = surface.width / surface.height;
      const upright = smooth(1.45, 0.55, aspect);
      // A hand on the glass wants to see all of it
      const free = look.rested < REST || story.held ? 0 : 1;
      const lean = 0.1 * smooth(5, 1, charge) * (1 - upright);
      const goals = story.plugged
        ? since < 0.75
          ? [atWindow, atPlug]
          : [0, 0]
        : [
            (lean + (1 - lean) * smooth(0.5, 1.5, empty)) * free,
            smooth(BREATH - 0.75, BREATH + 0.1, empty) * free,
          ];
      const pace = story.plugged ? 4.5 : 3.2;
      atWindow += (goals[0]! - atWindow) * (1 - Math.exp(-pace * dt));
      atPlug += (goals[1]! - atPlug) * (1 - Math.exp(-pace * dt));
      eye[2] = CAMERA.near + (CAMERA.far - CAMERA.near) * upright;
      const wide = Math.max(mix(CAMERA.wide, CAMERA.narrow, upright), CAMERA.tall * aspect);
      const shot = (from: typeof WINDOW_SHOT) =>
        Math.min(Math.max(mix(from.half, from.upright, upright), from.half * 0.6 * aspect), wide);
      const half = mix(mix(wide, shot(WINDOW_SHOT), atWindow), shot(PLUG_SHOT), atPlug);
      lens[0] = half / eye[2];
      lens[1] = lens[0] / aspect;
      look.drift +=
        ((look.over ? look.x - 0.5 : Math.sin(time * 0.23) * 0.22) - look.drift) *
        (1 - Math.exp(-2.5 * dt));
      const through = (of: number, window: number, plugAt: number) =>
        mix(mix(of, window, atWindow), plugAt, atPlug);
      const sway = look.drift * mix(0.55, 0.2, Math.max(atWindow, atPlug));
      eye[0] = sway + through(-0.28 * upright, WINDOW_SHOT.x, PLUG_SHOT.x);
      const tilt = through(CAMERA.target + 1.05 * upright, WINDOW_SHOT.y, PLUG_SHOT.y);
      pitch = Math.atan((CAMERA.height - tilt) / eye[2]);
      sign[0] = -3.28 - upright * 0.04;
      sign[1] = 3.86 + upright * 1.45;
      sign[2] = 1.4 + upright * 1.05;
      const pixel = (2 * lens[0] * eye[2]) / surface.width;
      room.write({
        eye: d.vec3f(...eye),
        right: d.vec3f(1, 0, 0),
        up: d.vec3f(0, Math.cos(pitch), -Math.sin(pitch)),
        forward: d.vec3f(0, -Math.sin(pitch), -Math.cos(pitch)),
        lens: d.vec2f(...lens),
        plug: d.vec3f(plug[0]! + (story.plugged ? story.shove : 0), plug[1]!, plug[2]!),
        shove: story.shove,
        sun: d.vec2f(
          BATTERY.x + (along - 0.5) * 2 * INNER.x,
          BATTERY.y + (height - 0.5) * 2 * INNER.y,
        ),
        exposure: gain * (1 - curtain * 0.93),
        ember: d.vec3f(EMBER[0] * ember, EMBER[1] * ember, EMBER[2] * ember),
        spark: story.plugged ? 1.35 * Math.exp(-since * 6) : 0.05 * smooth(0.1, 0.6, nearing),
        alarm,
        surge: story.plugged && since < 1 ? INNER.x + 0.4 - since * 7.5 : -99,
        paint: d.vec4f(paint[0]!, paint[1]!, paint[2]!, paint[3]! * pulse * night),
        number: d.vec3f(...sign),
        ink: d.vec2f(
          1 - smooth(0.2, 0.55, Math.max(atWindow, atPlug)),
          Math.max(Math.log2((number.height * pixel * 1.15) / sign[2]), 0),
        ),
        charging: story.plugged ? smooth(100, 92, charge) : 0,
        pixel,
        time,
      });

      if (charge !== baked) {
        const compute = frame.encoder.beginComputePass();
        atmosphere.place(d.vec3f(...sunOf(charge)), EYE_HEIGHT);
        // A moving sun leaves the air as it is
        if (baked < 0) atmosphere.bake(compute);
        else atmosphere.bakeSun(compute);
        compute.end();
        baked = charge;
      }
      number.record(frame, Math.round(charge));

      const inside = frame.encoder.beginRenderPass({
        colorAttachments: { view: picture.world.view },
      });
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
