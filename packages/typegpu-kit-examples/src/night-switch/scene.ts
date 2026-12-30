import { lighting, passes, targets, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { perlin3d } from '@typegpu/noise';
import { d } from 'typegpu';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createBuilder } from './builder.ts';
import { buildCursor, createCursor } from './cursor.ts';
import { createDither } from './dither.ts';
import { createDrawings } from './drawings.ts';
import { createInks, INKS, type InkName } from './inks.ts';
import { createMechanism } from './mechanism.ts';
import { createMotion } from './motion.ts';
import { createPaint } from './paint.ts';
import { createPointing } from './pointing.ts';
import { createShot } from './shot.ts';
import { buildSky } from './sky.ts';
import { buildBall, buildSwitch } from './switchgear.ts';
import { buildCyclist, buildTown } from './town.ts';

/** Side of a square as large as a 1280 × 800 picture, whose dots and lines others scale from. */
const STANDARD = Math.sqrt(1280 * 800);

/** A dark mode switch as big as a building, whose ball is the sun: flipping it brings the night. */
export async function createScene(root: Scope, surface: Surface) {
  const values = {
    /** Pixels between dots at half tone, on a 1280 × 800 picture. */
    dots: 5.8,
    /** 0 adds dots with tone, 1 grows them. */
    growth: 0.55,
    /** Sticks dots to surfaces rather than the screen. */
    glued: true,
    inks: 'poster' as InkName,
    sound: true,
  };

  const audio = createAudio(() => values.sound);
  const shot = createShot(root, surface);
  const { view } = shot;
  const mechanism = createMechanism({
    hit(strength, night, latched) {
      audio.clunk(strength, night, latched);
      if (latched) shot.kick(strength);
    },
  });
  const cursor = createCursor();
  const motion = createMotion(root);
  const dither = createDither(root);
  const noise = perlin3d.staticCache({ root, size: d.vec3u(16) });

  const solids = createBuilder();
  buildSwitch(solids);
  const glows = buildTown(solids);
  const others = createBuilder();
  buildBall(others);
  // Its strokes are too thin for the shadow map to hold
  buildCyclist(others);
  buildSky(others);
  buildCursor(others);

  const paint = createPaint(root, motion, glows);
  const screen = targets.create(root, surface, {
    ink: { format: 'r8unorm', sampled: true },
    smooth: { format: 'r8unorm', samples: 4, transient: true },
    depth: { format: 'depth24plus', samples: 4, transient: true },
  });
  const shadow = lighting.pointShadow(root, () => motion.light, { size: 1024, filter: 4 });
  shadow.cast([0]);

  const drawings = createDrawings(root, { solids, others, motion, paint, dither });
  shadow.add(drawings.solids);
  const world = passes
    .create(root, {
      camera: view,
      color: screen.smooth,
      resolve: screen.ink,
      depth: screen.depth,
      label: 'night switch',
    })
    .pipe(shadow.inject())
    .pipe(noise.inject());
  world.add(drawings.solids, drawings.land, drawings.others);

  const inks = createInks(root, surface, screen.ink);
  await root.compile();

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      dots: { label: 'dot spacing', min: 3, max: 14, step: 0.1 },
      growth: { label: 'more dots ↔ bigger dots', min: 0, max: 1, step: 0.01 },
      glued: { label: 'dots stick to surfaces' },
      inks: { options: INKS },
      sound: {},
    },
    write() {
      fitLook();
      inks.choose(values.inks);
    },
    actions: { flip: () => pointing.flip() },
  };

  const fitLook = () => {
    const scale = Math.sqrt(surface.width * surface.height) / STANDARD;
    dither.look.write({
      spacing: Math.max(3, values.dots * scale),
      growth: values.growth,
      glued: values.glued ? 1 : 0,
    });
    drawings.line.write(Math.max(0.8, 1.6 * scale));
  };
  fitLook();

  const pointing = createPointing({ view, mechanism, audio });
  root.add(audio);
  let time = 0;

  return {
    view,
    settings,
    pointing,

    frame(frame: Frame) {
      if (screen.fit()) fitLook();
      // After a hitch everything goes on together from where it was
      const dt = Math.min(frame.dt, 0.1);
      time += dt;
      mechanism.update(dt, pointing.busy);
      if (cursor.update(dt, mechanism.show)) {
        audio.click();
        shot.kick(0.3);
      }
      motion.write(mechanism, cursor, shot.upright, time);
      audio.update(dt, Math.abs(mechanism.speed), mechanism.night === 1);
      shot.update(dt, mechanism.show, pointing.rolling);
      inks.write(mechanism, dt);

      shadow.record(frame);
      world.record(frame);
      inks.record(frame);
    },
  };
}
