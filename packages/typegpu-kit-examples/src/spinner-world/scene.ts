import {
  bloom,
  finish,
  mipmaps,
  passes,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAir } from './air.ts';
import { createAudio } from './audio.ts';
import { chart, RING, sunAt, TURN, turnAt, wrap, type Pose } from './journey.ts';
import { createNoise } from './land.ts';
import { createPlace, onIslet, Shown } from './place.ts';
import { createPlanet, Eye } from './planet.ts';
import { createSpin } from './spin.ts';
import { createWords, Page } from './words.ts';

const HDR = 'rgba16float';
/** Most pixels the air is marched through: a larger picture is drawn at this size and scaled up. */
const MOST_PIXELS = 2.3e6;
/** Kilometres from the bench within which it is drawn, and the phone's next page with it. */
const PLACE_NEAR = 4;
const PAGE_NEAR = 0.008;
/** The sine of the sun's depth at which the eye is fully open, and the stops it opens. */
const DARK = 0.2;
const NIGHT_STOPS = 4.5;
/** Most seconds of the way in that the wheel can owe. */
const FARTHEST = 5;
/** Saturation and contrast after the tone curve. */
const LOOK = { saturation: 1.5, contrast: 1.2 };

export interface SceneOptions {
  /** The words' font. */
  readonly font: Baked;
}

/** The next page has no bench before it yet. */
const nothing = (_origin: d.v3f, _dir: d.v3f) => {
  'use gpu';
  return false;
};

const unit = (value: number) => Math.min(1, Math.max(0, value));

const grade = (color: d.v3f) => {
  'use gpu';
  const grey = tone.luminance(color);
  const rich = std.max(std.mix(d.vec3f(grey), color, LOOK.saturation), d.vec3f());
  return std.pow(rich, d.vec3f(LOOK.contrast));
};

/**
 * A loading spinner that is a planet's lit air. The eye falls in from a long lens to a phone on a
 * bench, whose screen shows the next spinner, drawn as this one was: the loop has no seam.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const size = targets.scaled(surface, () =>
    Math.min(1, Math.sqrt(MOST_PIXELS / (surface.width * surface.height))),
  );
  const screen = targets.create(root, size, {
    hdr: { format: HDR, sampled: true },
    page: { format: HDR, sampled: true, storage: true, mips: 7 },
  });
  const values = { speed: 1, air: 1.4, haze: 0.8, clouds: 0.6, sound: true };
  const air = createAir(root, { rayleigh: values.air, haze: values.haze });
  const noise = createNoise(root);
  const font = text.font(root, options.font);

  /** One spinner: the page on the screen, or the next one on the phone. */
  const spinner = (hidden: (origin: d.v3f, dir: d.v3f) => boolean) => {
    const eye = root.createUniform(Eye);
    const page = root.createUniform(Page);
    const words = createWords(root, font, page);
    const planet = createPlanet({ eye, air, noise, hidden });
    return { eye, page, words, planet };
  };
  const here = spinner(onIslet);
  const next = spinner(nothing);
  const shown = root.createUniform(Shown);
  const place = createPlace(root, { eye: here.eye, shown, page: screen.page, air, noise });

  const nextPass = passes.create(root, { color: screen.page });
  nextPass.add(next.planet.drawing, next.words.drawing);
  const levels = mipmaps.create(root, screen.page, { combine: mipmaps.mean });
  let near = false;
  const far = passes.create(root, { color: screen.hdr });
  far.add(here.planet.drawing, here.words.drawing);
  const close = passes.create(root, { color: screen.hdr, shared: [screen.page] });
  close.add(here.planet.drawing, place.drawing, here.words.drawing);

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.4 } });
  const final = finish.create(root, {
    source: screen.hdr,
    format: surface.format,
    tone: tone.agx,
    glow,
    grade,
  });
  await root.compile();

  const spin = createSpin();
  const audio = createAudio();
  let day = 0;
  /** Which air the tables hold, and which the settings ask for. */
  let baked = 0;
  let asked = 1;
  let grown = false;
  let clock = 0;
  let time = 0;
  /** Seconds the wheel still has to travel. */
  let travel = 0;
  let aspect = 0;
  /** How far the eye has opened to the night, from 0 to 1. */
  let open = 0;
  let way = chart(1);

  const show = (
    view: ReturnType<typeof spinner>,
    pose: Pose,
    t: number,
    caption: number,
    adapted: number,
  ) => {
    const sun = sunAt(turnAt(t) + spin.turned, pose.tilt);
    view.eye.write({
      position: d.vec3f(...pose.position),
      pixel: (2 * pose.half) / screen.height,
      right: d.vec3f(...pose.right),
      exposure: pose.exposure * 2 ** (adapted * pose.grounded * NIGHT_STOPS),
      up: d.vec3f(...pose.up),
      stars: pose.stars,
      forward: d.vec3f(...pose.forward),
      glare: pose.glare,
      sun: d.vec3f(...sun),
      airglow: pose.airglow,
      clouds: values.clouds,
      weather: pose.weather,
      cities: pose.cities,
      time,
      page: pose.page,
      tint: pose.tint,
      night: adapted * pose.grounded,
    });
    view.page.write({
      size: pose.ring / RING,
      middle: pose.middle,
      light: unit(3.2 - (1.6 * pose.ring) / RING),
      caption,
    });
    view.words.say(spin.shown > 0.01 ? spin.days + 1 : 0);
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      speed: { min: 0, max: 3, step: 0.05 },
      air: { min: 0.3, max: 4, step: 0.05 },
      haze: { min: 0, max: 5, step: 0.05 },
      clouds: { min: 0, max: 1, step: 0.01 },
      sound: {},
    },
    write(key) {
      if (key !== undefined && key !== 'air' && key !== 'haze') return;
      air.write({ rayleigh: values.air, haze: values.haze });
      asked++;
    },
  };

  const pointing: Pointing = {
    drag(x, y, start) {
      if (start) audio.wake();
      const pose = way.poseAt(clock);
      spin.drag((x * 2 - 1) * aspect, 1 - y * 2 - pose.middle, start, pose.ring);
    },
    end() {
      // A touch may start sound only as it lifts
      audio.wake();
      spin.release();
    },
    press() {
      audio.wake();
      spin.kick();
    },
    zoom(by) {
      travel = Math.max(-FARTHEST, Math.min(FARTHEST, travel - Math.log(by) * 2.5));
    },
  };

  return {
    settings,
    pointing,
    destroy: () => audio.destroy(),

    frame(frame: Frame) {
      if (screen.width / screen.height !== aspect) {
        aspect = screen.width / screen.height;
        way = chart(aspect);
      }
      time += frame.dt;
      const step = travel * (1 - Math.exp(-frame.dt * 7));
      travel -= step;
      clock = wrap(clock + (spin.held ? 0 : frame.dt * values.speed) + step);
      const pose = way.poseAt(clock);
      spin.update(frame.dt, pose.grounded);
      audio.update(spin.speed, spin.days > day, values.sound);
      day = spin.days;
      // The eye opens as the sun goes under at the bench, as a camera's exposure does
      const [, height] = sunAt(turnAt(clock) + spin.turned, pose.tilt);
      const dark = unit((0.01 - height) / DARK);
      open += (dark - open) * (1 - Math.exp(-frame.dt * 4));
      const caption = spin.shown * unit(pose.ring * 4 - 1.6) * unit(pose.km / 0.0012 - 1);
      show(here, pose, clock, caption, open);
      shown.write({
        half: d.vec2f(...way.half),
        span: d.vec2f(...way.span),
        rows: screen.page.output.props.size[1] ?? 1,
        tap: pose.tap,
        parted: pose.parted,
        glance: pose.glance,
      });
      final.settings.patch({ glowIntensity: pose.glow });
      near = pose.km < PLACE_NEAR;

      if (baked !== asked) {
        const baking = asked;
        const pass = frame.encoder.beginComputePass();
        air.bake(pass);
        if (!grown) noise.bake(pass);
        pass.end();
        frame.afterSubmit(() => {
          grown = true;
          baked = baking;
        });
      }
      if (pose.km < PAGE_NEAR) {
        const ahead = way.poseAt(clock - TURN);
        show(next, ahead, clock - TURN, 0, open);
        nextPass.record(frame);
        const pass = frame.encoder.beginComputePass();
        levels.record(pass);
        pass.end();
      }
      (near ? close : far).record(frame);
      glow.record(frame);
      final.record(frame, surface.view(frame));
    },
  };
}
