import {
  bloom,
  cameras,
  clock,
  finish,
  passes,
  targets,
  text,
  tone,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Loaded } from '../assets.ts';
import type { Settings } from '../settings.ts';
import type { assets } from './assets.ts';
import { createSound } from './audio.ts';
import { createDay, lightAt } from './day.ts';
import { createCast } from './cast.ts';
import { createClouds } from './clouds.ts';
import { createDam } from './dam.ts';
import { clamp, fly, lerp, planeAt } from './flight.ts';
import { createGauge } from './gauge.ts';
import { createGrain } from './grain.ts';
import { createLabels } from './labels.ts';
import { createPrint, kinds, type Kind } from './print.ts';
import { createProps } from './props.ts';
import { createStory } from './story.ts';
import { createRubble } from './rubble.ts';
import { createSpray } from './spray.ts';
import { createSurface } from './surface.ts';
import { createTerrain, DIG } from './terrain.ts';
import { createWater, STEP } from './water.ts';

/** Depth of water in the last ring that unlocks. */
const FULL = 0.24;
/** Rounds of combing a second while a print grows, and to grow the first. */
const COMB = { rate: 1 / 240, first: 60 };
/** Seconds of flood in a second of the story. */
const PACE = 1.35;
/** The stroke the idle screen digs, in seconds of its press and shares of the surface. */
const GHOST = { from: 2.15, takes: 0.75, start: [0.3, 0.66], end: [0.56, 0.4] } as const;
/** Seconds from the unlock until it is dark enough for the beam to set off. */
const DUSK = 0.75;
/** Seconds of holding that unlock whatever the water did. */
const LONGEST = 16;
/** How far from the middle a press may land, in world units. */
const PRESSED = { x: 2.4, z: 3.4 };

type Point = readonly [x: number, z: number];

export interface Options {
  /** Where the prints come from. Default a series that every visit repeats. */
  readonly random?: () => number;
}

/** Numbers from 0 to 1, the same after each load. */
function series(state: number) {
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export async function createScene(
  root: Scope,
  surface: Surface,
  options: Loaded<typeof assets> & Options,
) {
  const values = { print: 'surprise' as Kind | 'surprise', flood: 1, hills: 1, sound: 0.6 };

  const { random = series(11) } = options;

  const print = createPrint(root);
  const water = createWater(root, print);
  const day = createDay(root);
  const grain = createGrain(root);
  const land = createSurface(root, water, print, day);
  const cast = createCast(root, { print, surface: land, day });
  const props = createProps(root, { cast, surface: land, day });
  const spray = createSpray(root, { surface: land, day });
  const rubble = createRubble(root, { surface: land, day });
  const clouds = createClouds({ day, grain });
  const gauge = createGauge(root, land);
  const labels = createLabels(root, text.font(root, options.font));
  const view = cameras.orbit(root, {
    size: surface,
    target: [0, 0, 0],
    distance: 20,
    near: 0.2,
    far: 160,
    pitchRange: [-1.58, 1.58],
    distanceRange: [0.5, 100],
  });

  const screen = targets.create(root, surface, {
    color: { format: 'rgba16float', samples: 4 },
    depth: { format: 'depth24plus', samples: 4 },
    hdr: { format: 'rgba16float', sampled: true },
  });
  const scene = passes.create(root, {
    label: 'country',
    color: screen.color,
    resolve: screen.hdr,
    depth: screen.depth,
    camera: view,
  });
  scene.add(...createTerrain({ day, surface: land, grain }).drawings);
  scene.add(...props.drawings, rubble.drawing);
  scene.add(spray.drawing, clouds.drawing, labels.drawing);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.05 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: tone.aces,
    settings: { vignette: 0.3, exposure: 0.86, glowIntensity: 0.12 },
  });
  await root.compile();

  const story = createStory();
  const sound = root.add(createSound());
  const steps = clock.fixedStep({ step: STEP, maxSteps: 24 });
  const combs = clock.fixedStep({ step: COMB.rate, maxSteps: 12 });
  let time = 0;
  let seed = 31;
  let fresh = true;
  let turn = 0;
  let open = 0;
  let filled = 1;
  const dam = createDam();
  /** The sounds this print has made. */
  const heard = new Set<string>();

  /** The finger on the surface, and where it last touched the land. */
  const finger = { x: 0.5, y: 0.6, down: false, moved: false };
  let dug: Point | undefined;
  let touch: Point = [0, 1];
  /** Where the digging fingertip glows, and how brightly. */
  let tip: Point = [0, 0];
  let glows = 0;
  let aspect = 1;
  const lean: [number, number] = [0, 0];
  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const under = [0, 0, 0];
  const landAt = (height: number, x = finger.x, y = finger.y): Point | undefined => {
    view.rayAt(x, y, ray);
    const hit = cameras.hitHeight(ray, height, under);
    return hit ? [under[0]!, under[2]!] : undefined;
  };

  const choose = () => {
    const at = finger.down ? landAt(0) : undefined;
    touch = at
      ? [
          Math.max(-PRESSED.x, Math.min(PRESSED.x, at[0])),
          Math.max(-PRESSED.z, Math.min(PRESSED.z, at[1])),
        ]
      : [0, 0];
    seed = 1 + random() * 90;
    turn++;
    const kind = values.print === 'surprise' ? kinds[turn % kinds.length]! : values.print;
    print.choose(kind, seed, random, touch[0], touch[1]);
    combs.reset();
    gauge.reset();
    open = 0;
    dam.reset();
    heard.clear();
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      print: { label: 'print', options: ['surprise', ...kinds] },
      flood: { label: 'flood speed', min: 0.4, max: 1.8, step: 0.1 },
      hills: { label: 'hills', min: 0.4, max: 1.5, step: 0.05 },
      sound: { label: 'sound', min: 0, max: 1, step: 0.05 },
    },
    write() {
      sound.volume = values.sound;
    },
  };

  return {
    settings,
    pointing: {
      drag(x: number, y: number, start: boolean) {
        Object.assign(finger, { x, y, down: true, moved: finger.moved || !start });
        if (!start) return;
        dug = undefined;
        finger.moved = false;
        story.press();
        sound.press();
      },
      end() {
        finger.down = false;
        story.release();
        sound.release();
      },
    },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 1 / 15);
      // Set back while nothing moves, for the shaders to keep its fractions
      time = story.still && time > 900 ? 1 : time + dt;
      story.update(dt);
      const { latest } = gauge;
      if (
        story.phase === 'held' &&
        story.dive === 1 &&
        story.held > 2 &&
        (latest.depth > FULL || story.held > LONGEST)
      ) {
        story.unlock();
      }
      const pass = frame.encoder.beginComputePass({ label: 'ridges, water and light' });
      if (fresh) {
        grain.bake(pass);
        const kind = values.print === 'surprise' ? 'right loop' : values.print;
        print.choose(kind, seed, random, 0, 0);
        print.spread(100, 0.8);
        print.grow(pass, COMB.first);
      } else if (story.takePress()) {
        choose();
      }
      const growing = story.growing && !fresh;
      if (growing) {
        print.spread(story.spread, story.held < 0.12 ? 0.35 : 0);
        print.grow(pass, combs.update(dt));
      }

      // Digging follows the finger over the land, once the view has come down to it
      let dig = 0;
      let stroke = d.vec4f();
      const across = surface.width / surface.height;
      if (across !== aspect) dug = undefined;
      aspect = across;
      // The idle screen shows how it is done
      const shown = (story.held - GHOST.from) / GHOST.takes;
      const ghost = story.phase === 'held' && !story.touched && shown > 0 && shown < 1;
      // A stroke that ended since the last frame still counts
      const digs =
        (finger.down && story.phase === 'held') || (finger.moved && story.phase === 'released');
      if (ghost || (digs && story.dive > 0.85)) {
        const { start, end } = GHOST;
        const at = ghost
          ? landAt(-0.05, lerp(start[0], end[0], shown), lerp(start[1], end[1], shown))
          : landAt(-0.05);
        if (at && dug && (ghost || finger.moved)) {
          stroke = d.vec4f(dug[0], dug[1], at[0], at[1]);
          dig = DIG;
        }
        dug = at;
        finger.moved = false;
        if (at) tip = at;
      } else if (!finger.down) dug = undefined;
      glows += ((dig > 0 ? 1 : 0) - glows) * clock.ease(dt, 9);
      if (story.phase === 'held' || dam.broken > 0) {
        dam.update(dt, latest.outside, story.held);
      }
      const { gap } = dam;
      open = story.flooding ? open + dt : 0;
      water.flow.write({
        gate: story.flooding ? 6 : 0,
        open: 0.35 + open * 3,
        drain: story.draining ? 0.07 : 0,
        plug: story.draining ? 0.5 : 0,
        stroke,
        dig,
        breach: d.vec4f(...dam.line),
        gap,
        seed,
        laid: fresh ? 100 : story.spread - 0.6,
        fill: fresh ? 1 : 0,
        touch: d.vec2f(touch[0], touch[1]),
      });
      if (growing || fresh) water.lay(pass);
      if (dig + gap > 0) water.dig(pass);
      const moving = !story.still || time < 0.1;
      // What rides the water keeps to the steps it truly took
      const ran = moving ? steps.update(dt * PACE * values.flood * dam.pace) : 0;
      if (ran > 0) water.step(pass, ran);
      const flowed = ran * STEP;

      filled += ((story.filled ? 1 : 0) - filled) * clock.ease(dt, 7);
      const unlocked = story.unlocked;
      const hour = lightAt(story.hour);
      const beam =
        clamp((unlocked - DUSK + 0.3) / 0.3) * clamp(story.dive * 2.5) * (0.12 + 0.88 * hour.night);
      day.uniform.write({
        ...hour,
        time,
        swept: Math.max(0, unlocked - DUSK) * 3.9,
        beam,
        touch: d.vec2f(touch[0], touch[1]),
        front: story.front,
        relief: story.relief,
        hills: values.hills,
        glyph: 1,
        pulse: story.pulse,
        wave: story.wave,
        surge: story.surge,
        filled,
        opened: story.opened,
        plane: planeAt(story.held),
        finger: d.vec3f(tip[0], tip[1], glows),
        cracked: dam.cracked,
      });
      if (moving) {
        const laid = growing || fresh;
        land.prepare(pass, flowed, laid);
        if (laid) cast.place(pass, seed);
        else cast.prepare(pass, flowed);
        spray.prepare(pass, dt * dam.pace, story.flooding ? dam.spray : 0);
        rubble.prepare(pass, flowed / PACE, dam.broken);
        gauge.prepare(pass);
      }
      pass.end();
      if (moving) gauge.capture(frame);
      for (const part of [props, spray, rubble, clouds]) part.show(moving);
      props.light(hour.night > 0, beam > 0);
      fresh = false;

      const [towardsX, towardsY] = finger.down ? [finger.x * 2 - 1, finger.y * 2 - 1] : [0, 0];
      const ease = clock.ease(dt, 2.5);
      lean[0] += (towardsX - lean[0]) * ease;
      lean[1] += (towardsY - lean[1]) * ease;
      const home = story.unlocked > 0;
      fly(view.goal, story.held, story.dive, dam.watched, home, aspect, lean);
      const { shake } = dam;
      view.goal.target[0] += Math.sin(time * 71) * shake;
      view.goal.target[1] += Math.sin(time * 93 + 1) * shake;
      view.jump();
      labels.write({
        clock: story.clock,
        hint: story.hint,
        large: story.unlocked > 0,
        alpha: clamp(1 - story.dive * 5),
        light: 1.6 * story.surge * Math.exp(-(((story.wave - 7) / 1.2) ** 2)),
      });
      for (const [event, happened] of [
        ['crack', dam.cracked > 0],
        ['burst', dam.broken > 0],
        ['unlock', story.phase === 'open' && story.opened > 0],
      ] as const) {
        // What the idle screen did stays unheard when a finger takes over
        if (happened && !heard.has(event)) {
          heard.add(event);
          if (story.touched) sound[event]();
        }
      }
      sound.update(
        story.touched && !story.still ? clamp(latest.speed * 1.1) * clamp(story.dive) : 0,
        story.touched && story.phase === 'held' ? Math.sin(Math.PI * clamp(story.held / 2)) : 0,
      );

      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
