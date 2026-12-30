import {
  bloom,
  cameras,
  environment,
  finish,
  instances,
  lighting,
  meshPool,
  passes,
  shading,
  targets,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { Bit, flatly, look, Look } from './bits.ts';
import { createCrank, createStroke } from './crank.ts';
import { COLORS, createDevice, studio, TEETH, type ColorName } from './device.ts';
import { createParade } from './parade.ts';

const HDR = 'rgba16float';
const SAMPLES = 4;
/** The picture height that `spacing` is in pixels of, so a poster and a phone show equal dots. */
const DRAWN = 800;
/** The vertical field of view, and the narrowest picture that holds the parade at full size. */
const FOV = 0.5;
const FITS = 1.02;
/** The width of an outline in pixels of that height. */
const OUTLINE = 1.7;
/** The fewest pixels that still read as dots and as a line. */
const LEAST = { spacing: 3, outline: 1.2 };
/** The step in seconds that plays the show up to its opening. */
const LEAD = 1 / 60;
/** Paper and ink as light before the tone curve. */
const PAPER = [1.16, 1.0, 0.76] as const;
const INK = [0.012, 0.009, 0.014] as const;

/** A console whose crank turns a tiny 1-bit planet, until the planet outgrows the screen. */
export async function createScene(root: Scope, surface: Surface) {
  const screen = targets.create(root, surface, {
    color: { format: HDR, samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
    hdr: { format: HDR, sampled: true },
  });
  const view = cameras.orbit(root, {
    size: surface,
    target: [0.25, -0.4, 0.95],
    distance: 12.4,
    yaw: 0.42,
    pitch: 0.86,
    fov: FOV,
    near: 1,
    far: 160,
    pitchRange: [0.45, 1.3],
    distanceRange: [6, 40],
    damping: 5,
  });

  const room = environment.create(root, { size: 256 });
  const light = lighting.create(root, {
    shadow: { extent: 13, center: [0, 0, 0.5], size: 2048 },
    shading: { ambient: room.ambient, sunShadow: shading.softSun(0.09, 28) },
    settings: {
      sunDirection: [-0.66, 0.8, 0.3],
      sunColor: [1, 0.93, 0.82],
      sunIntensity: 1.9,
      skyIntensity: 1,
    },
  });
  const lights = room.add(studio);

  const values = {
    color: 'vermilion' as ColorName,
    dots: 4.8,
    gearing: 1,
    negative: false,
    sound: true,
  };
  const looks = root.createUniform(Look, {
    paper: PAPER,
    ink: INK,
    spacing: values.dots,
    outline: 0.012,
    negative: 0,
    depth: 1,
  });

  const pool = meshPool.create(root);
  const device = createDevice(root, pool);
  const bits = instances.create(root, pool, { kind: Bit, capacity: 1100 });
  const glows = instances.create(root, pool, { kind: Bit, capacity: 8 });
  const parade = createParade(bits, glows, pool);

  const scene = passes
    .create(root, {
      color: screen.color,
      resolve: screen.hdr,
      depth: screen.depth,
      camera: view,
    })
    .pipe(light.inject());
  const solid = device.things.renderer();
  const [drawn, glowing] = [bits, glows].map((each) =>
    each.renderer().pipe((cfg) => flatly(cfg).with(look, looks)),
  ) as [ReturnType<typeof bits.renderer>, ReturnType<typeof bits.renderer>];
  scene.add(solid, drawn, glowing, device.panes.renderer({ blend: 'clear' }));
  light.shadow.add(solid, drawn);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.6 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    tone: tone.neutral,
    glow,
    settings: { vignette: 0.28, glowIntensity: 0.07 },
  });
  await root.compile();

  const audio = root.add(createAudio());
  const crank = createCrank(TEETH, (tooth, way) => {
    if (values.sound) audio.tooth(tooth, way);
  });
  const stroke = createStroke(view, crank);

  const pointing: Pointing = {
    press(x, y) {
      audio.wake();
      stroke.tap(x, y);
    },
    drag(x, y, start) {
      audio.wake();
      stroke.drag(x, y, start, surface.width / surface.height);
    },
    end: stroke.end,
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      color: { label: 'colour', options: Object.keys(COLORS) as ColorName[] },
      dots: { label: 'dot spacing', min: 2.5, max: 12, step: 0.1 },
      gearing: { min: 0.5, max: 4, step: 0.1 },
      negative: {},
      sound: {},
    },
    write() {
      device.paint(values.color);
      looks.patch({ negative: values.negative ? 1 : 0 });
    },
  };

  let baked = false;
  let fitted = 0;
  let stepped = 1;
  let spaced = 0;
  let outlined = 0;

  const move = (dt: number) => {
    crank.update(dt, values.gearing);
    const { yaw, pitch } = view.pose;
    parade.update({
      dt,
      angle: crank.shown,
      out: crank.out,
      unwinding: crank.unwinding,
      handled: crank.handled,
      looking: [
        -Math.sin(yaw) * Math.cos(pitch),
        -Math.sin(pitch),
        -Math.cos(yaw) * Math.cos(pitch),
      ],
    });
    device.crank(crank.shown);
  };

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      const aspect = surface.width / surface.height;
      if (aspect !== fitted) {
        // A narrow picture steps back until the parade fits its width
        const back = Math.max(1, FITS / aspect);
        view.goal.distance *= back / stepped;
        stepped = back;
        fitted = aspect;
        if (!baked) view.jump();
      }
      const size = Math.min(surface.height, surface.width / FITS) / DRAWN;
      const spacing = Math.max(values.dots * size, LEAST.spacing);
      const wide = Math.max(OUTLINE * size, LEAST.outline);
      const outline = (wide * view.pose.distance * 2 * Math.tan(FOV / 2)) / surface.height;
      if (spacing !== spaced || Math.abs(outline - outlined) > 1e-4) {
        looks.patch({ spacing, outline });
        spaced = spacing;
        outlined = outline;
      }

      const dt = Math.min(frame.dt, 0.05);
      view.update(frame.dt);
      if (!baked) {
        // The show opens on the last moment of its loop, which it plays up to unseen
        while (crank.remaining > LEAD) move(LEAD);
      }
      move(dt);
      if (values.sound) audio.world(crank.unwinding, parade.risen);

      if (!baked) room.bake(frame, lights);
      baked = true;
      light.shadow.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
