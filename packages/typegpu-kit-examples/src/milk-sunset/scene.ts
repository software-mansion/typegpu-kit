import {
  bloom,
  clock,
  finish,
  passes,
  targets,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createBar } from './bar.ts';
import { createCaustics } from './caustics.ts';
import { createNoise, INNER, OUTER, REACH, RIM, SEA, TOP, World } from './glass.ts';
import { createLight } from './light.ts';
import { createMenu } from './menu.ts';
import { createMilk, STEP } from './milk.ts';
import { createShow } from './show.ts';
import { createThings } from './things.ts';
import { createTumbler } from './tumbler.ts';

const LOOK = { exposure: 1, vignette: 0.3, glowIntensity: 0.09 };
/** Distance from the eye to the glass's axis: the whole bar, and an evening at sea. */
const AWAY = [8.2, 3.75] as const;
/** Heights of the eye and of what it looks at, for each. */
const EYE = [2.1, SEA + 0.85] as const;
/** How much higher it looks for a drop on its way. */
const LIFT = 0.46;
const LOOKS = [1.36, SEA + 0.52] as const;
/** The least height and width of the bar in view, at the glass. */
const VIEW = { tall: 4.6, wide: 2.95 };
/** How much a push of the pointer moves the drink. */
const SPOON = 0.15;
/** The torch's bearing beside the menu, which it never stands behind. */
const BESIDE_MENU = -0.62;

const mix = (range: readonly [number, number], t: number) => range[0] + (range[1] - range[0]) * t;

/** Film for an evening: `neutral` keeps the reds red, and `aces` lets the sun burn to gold. */
const film = (color: d.v3f) => {
  'use gpu';
  return std.mix(tone.neutral(color), tone.aces(color), 0.55);
};

export interface SceneOptions {
  /** The menu's font. */
  readonly font: Baked;
}

/** A bar menu whose glass holds a sunset: a torch's light scattered by a drop of milk. */
export async function createScene(root: Scope, surface: Surface, { font }: SceneOptions) {
  const audio = createAudio();
  root.add(audio);
  const show = createShow((sound) => audio.play(sound));
  const { state } = show;

  const screen = targets.create(root, surface, { hdr: targets.HDR });
  const world = root.createUniform(World);
  const noise = createNoise(root);
  const milk = createMilk(root, noise);
  const things = createThings(world, noise);
  const light = createLight(root, { world, milk, things: things.distance });
  const caustics = createCaustics(root, { world, milk, noise });
  const bar = createBar(world, noise);
  const tumbler = createTumbler({ world, noise, milk, light, things, bar, caustics });
  const menu = createMenu(root, surface, font);

  const picture = passes.drawing({
    ...passes.fullScreen,
    draw(pass) {
      pass.setBindGroup(milk.layout, milk.group);
      pass.setBindGroup(light.layout, light.group);
      pass.draw(3);
    },
    label: 'milk sunset',
    pixelOf: ({ position, uv }) => {
      'use gpu';
      const clip = d.vec2f(uv.x * 2 - 1, 1 - uv.y * 2);
      // Two rays a pixel, half a step of the march apart, smooth what has edges
      const off = d.vec2f(0.5, 0.5) * (uv / position.xy);
      const jitter = std.fract(
        52.9829189 * std.fract(std.dot(position.xy, d.vec2f(0.06711056, 0.00583715))),
      );
      const one = tumbler.pixel(clip + off, jitter);
      if (!tumbler.detailed(clip)) {
        return d.vec4f(one, 1);
      }
      const other = tumbler.pixel(clip - off, std.fract(jitter + 0.5));
      return d.vec4f((one + other) * 0.5, 1);
    },
  });
  const scene = passes.create(root, { color: screen.hdr });
  scene.add(picture, menu.shapes, menu.text);
  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.4, knee: 0.6 } });
  const final = finish.create(root, {
    format: surface.format,
    source: screen.hdr,
    glow,
    tone: film,
    settings: LOOK,
  });
  await root.compile();

  const values = { fog: state.fat, violette: state.violet, menu: true, sound: true };
  const sim = clock.fixedStep({ step: STEP, maxSteps: 3 });
  const pressed = [0, 0, 0];
  let started = false;
  let menuShown = 1;
  /** How visible the menu is: it leaves as the eye goes closer. */
  const menuFade = () => menuShown * Math.max(0, 1 - state.zoom * 3.5);
  const captions = () => {
    // Beside a wide picture's glass there is room for the names until the eye moves in
    const wide = surface.width > surface.height * 1.5;
    return {
      title: wide ? menuShown * Math.min(1, Math.max(0, 4.9 - state.zoom * 13)) : menuFade(),
      caption: wide ? menuShown : menuFade(),
    };
  };

  /** Where the eye stands, for the uniform and for rays under the pointer. */
  const lens = () => {
    const aspect = surface.height / surface.width;
    const z = state.zoom;
    const tall = Math.max(VIEW.tall, VIEW.wide * aspect);
    const eye = [mix(EYE, z), mix(AWAY, z)] as const;
    const down = mix(LOOKS, z) + LIFT * state.lift - eye[0];
    const length = Math.hypot(down, eye[1]);
    return {
      aspect,
      eye,
      forward: [down / length, -eye[1] / length] as const,
      tan: mix([tall / 2 / AWAY[0], Math.max(0.27, 0.25 * aspect)], z),
      shift:
        aspect < 1 ? ([0.27 * (1 - z), 0] as const) : ([0, -0.02 * (1 - z) - 0.16 * z] as const),
    };
  };
  const place = () => {
    const { aspect, eye, forward, tan, shift } = lens();
    world.write({
      eye: d.vec3f(0, eye[0], eye[1]),
      time: state.time,
      right: d.vec3f(1, 0, 0),
      aspect,
      up: d.vec3f(0, -forward[1], forward[0]),
      tan,
      forward: d.vec3f(0, forward[0], forward[1]),
      milk: state.milk,
      torch: d.vec3f(...show.torch()),
      fat: state.fat,
      violet: state.violet,
      drop: d.vec4f(state.drop.x, state.drop.y, state.drop.z, state.drop.radius),
      boat: d.vec4f(state.boat.x, SEA + 0.02, state.boat.z, state.boat.heading),
      shift: d.vec2f(shift[0], shift[1]),
      ripple: state.since,
      swell: state.swell,
      olive: state.olive,
      shown: state.shown,
      gain:
        1.05 /
        (1 + (1.05 + 0.4 * Math.abs(Math.sin(state.bearing)) + state.fat) * state.used ** 0.6),
    });
  };

  /** The ray under the pointer: a point `far` along it, in the scene. */
  const under = (x: number, y: number) => {
    const { aspect, eye, forward, tan, shift } = lens();
    const across = ((x * 2 - 1 - shift[0]) * tan) / aspect;
    const up = (1 - y * 2 - shift[1]) * tan;
    const dir = [across, forward[0] - forward[1] * up, forward[1] + forward[0] * up] as const;
    return {
      at: (far: number) =>
        [dir[0] * far, eye[0] + dir[1] * far, eye[1] + dir[2] * far] as [number, number, number],
      /** How far the ray goes to the far side of a cylinder about the glass's axis, if it meets it. */
      to(radius: number) {
        const a = dir[0] ** 2 + dir[2] ** 2;
        const b = eye[1] * dir[2];
        const inside = b * b - a * (eye[1] ** 2 - radius ** 2);
        return { far: (-b + Math.sqrt(Math.max(inside, 0))) / a, over: Math.max(-inside, 0) };
      },
      middle: -eye[1] / dir[2],
    };
  };

  /** Stands the torch where the pointer is, round the far side of the glass. */
  const carry = (x: number, y: number) => {
    const ray = under(x, y);
    const { far, over } = ray.to(REACH);
    const [px, py, pz] = ray.at(far);
    const round = Math.atan2(px, -pz);
    show.aim(
      round + Math.sign(px) * Math.min(0.4, Math.sqrt(over) * 0.12),
      py,
      surface.width > surface.height ? BESIDE_MENU : -Math.PI,
    );
  };

  const onGlass = (x: number, y: number) => {
    const ray = under(x, y);
    const [px, py] = ray.at(ray.middle);
    return Math.abs(px) < OUTER && py > 0 && py < RIM + 0.5;
  };
  /** Whether the pointer is on the sun, or near enough to take hold of it. */
  const onSun = (x: number, y: number) => {
    const ray = under(x, y);
    const [px, py] = ray.at(ray.to(REACH).far);
    const [tx, ty] = show.torch();
    return Math.hypot(px - tx, py - ty) < 0.62;
  };

  let hold: 'torch' | 'spoon' | undefined;
  let last: readonly [number, number, number] = [0, 0, 0];
  const pointing: Pointing = {
    press(x, y) {
      audio.wake();
      const found = menuFade() > 0.3 ? menu.hit(x, y) : undefined;
      show.touch();
      if (typeof found === 'number') {
        audio.play('pour');
        show.serve(found);
      } else if (found === 'drop') {
        pressed[0] = 1;
        show.release((Math.random() - 0.5) * 0.7, (Math.random() - 0.5) * 0.5);
      } else if (found === 'stir') {
        pressed[1] = 1;
        show.stir();
      } else if (found === 'olive') {
        pressed[2] = 1;
        show.toggleOlive();
      } else if (onGlass(x, y)) {
        const ray = under(x, y);
        show.release(Math.min(0.6, Math.max(-0.6, ray.at(ray.middle)[0])), -0.05);
      } else {
        carry(x, y);
      }
    },
    drag(x, y, start) {
      audio.wake();
      const ray = under(x, y);
      const at = ray.at(ray.middle);
      if (start) {
        hold = onGlass(x, y) && !onSun(x, y) ? 'spoon' : 'torch';
        last = at;
      }
      show.touch();
      if (hold === 'torch') {
        carry(x, y);
      } else {
        const push = [at[0] - last[0], at[1] - last[1]] as const;
        const cap = Math.min(1, 0.3 / Math.max(Math.hypot(...push), 1e-4)) * SPOON * 30;
        const inside = Math.min(1, (INNER * 0.9) / Math.max(Math.abs(at[0]), 1e-3));
        show.push(at[0] * inside, at[1], 0.05, push[0] * cap, push[1] * cap, 0);
        last = at;
      }
    },
    end() {
      hold = undefined;
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      fog: { label: 'fog (fat in the milk)', min: 0, max: 0.6, step: 0.01, live: true },
      violette: { label: 'violette (ozone)', min: 0, max: 1, step: 0.01, live: true },
      menu: {},
      sound: {},
    },
    write(key) {
      if (key === 'fog') show.goal.fat = values.fog;
      if (key === 'violette') show.goal.violet = values.violette;
      audio.set(values.sound);
    },
    actions: {
      'drop of milk': () => {
        show.touch();
        show.release(0, 0);
      },
      stir: () => {
        show.touch();
        show.stir();
      },
      olive: () => {
        show.touch();
        show.toggleOlive();
      },
    },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const steps = sim.update(frame.dt);
      show.update(Math.min(frame.dt, 3 * STEP), surface.height > surface.width);
      const compute = steps > 0 || !started ? frame.encoder.beginComputePass() : undefined;
      if (compute && !started) {
        started = true;
        noise.bake(compute);
      }
      if (compute && steps > 0) {
        // One write serves every step of the frame, so a drop's milk is shared among them
        const { x, z, radius, density, moves, push } = show.take(steps);
        milk.params.write({
          drop: d.vec4f(x, TOP - 0.16, z, radius),
          dropMilk: density / steps,
          dropMoves: d.vec3f(...moves),
          milk: state.milk,
          settling: show.settling,
          spread: show.spread,
          stir: d.vec3f(state.stir.x, state.stir.y, state.stir.z),
          time: state.time,
          push: d.vec3f(...push),
          keep: state.keep,
        });
        for (let i = 0; i < steps; i++) milk.step(compute);
      }
      values.fog = show.goal.fat;
      values.violette = show.goal.violet;
      place();
      if (compute && steps > 0) {
        light.record(compute, steps);
      }
      compute?.end();

      const ease = clock.ease(frame.dt, 6);
      for (let i = 0; i < pressed.length; i++) pressed[i]! *= 1 - ease;
      menuShown += (Number(values.menu) - menuShown) * ease;
      menu.lay({
        drink: state.drink,
        clock: show.hour(),
        fade: menuFade(),
        ...captions(),
        pressed,
      });

      if (steps > 0) {
        caustics.record(frame);
      }
      scene.record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
