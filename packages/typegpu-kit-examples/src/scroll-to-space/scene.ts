import {
  bloom,
  cameras,
  finish,
  passes,
  post,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import type { Settings } from '../settings.ts';
import { createAir } from './air.ts';
import { createAudio } from './audio.ts';
import { createBackdrop } from './backdrop.ts';
import { createBar } from './bar.ts';
import { createClouds } from './clouds.ts';
import { plane, station } from './craft.ts';
import { wordsOf } from './copy.ts';
import { COVERED, createFire, WAVE } from './fire.ts';
import { goose, kite } from './flyers.ts';
import { frog } from './frog.ts';
import { createHands } from './hands.ts';
import { createLand } from './land.ts';
import { layOut, place, type Stirred } from './layout.ts';
import { ease, FOV, heightAt, layerAt, PAGE, readable, shiftAt, towardsSun } from './page.ts';
import { createItems, createProp, ITEMS } from './props.ts';
import { createRide } from './ride.ts';
import { cookie, milk } from './snack.ts';
import type { Look } from './shapes.ts';
import { banner, footer, header } from './slabs.ts';
import { createTown } from './town.ts';
import { createWeather } from './weather.ts';
import { createWords } from './words.ts';

const HDR = 'rgba16float';
const LDR = 'rgba8unorm';
/** Hours of the day that the show goes through, a trip each. */
const HOURS = [18.6, 9.2, 20.1, 12.5];
const TAN = Math.tan(FOV / 2);

export interface SceneOptions {
  readonly font: Baked;
  /** Holds the page at this many screens from its bottom, such as for a still. Default none. */
  readonly page?: number;
  /** The hour of the first trip. Default 18.6. */
  readonly hour?: number;
}

/** A web page as tall as the air: its scroll position is the height that the sky is computed for. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const screen = targets.create(root, surface, {
    veil: { format: HDR, sampled: true, scale: 0.5 },
    hdr: { format: HDR, sampled: true },
    ldr: { format: LDR, sampled: true },
  });
  const view = cameras.custom(root);
  const pixel = root.createUniform(d.f32);
  const values = { hour: options.hour ?? HOURS[0]!, haze: 1.3, gravity: 1, sound: true };

  const weather = createWeather(root);
  const air = createAir(root);
  const land = createLand(air, weather);
  const town = createTown(air);
  const clouds = createClouds(root, air, weather);
  const backdrop = createBackdrop(root, { air, land, town, clouds, veil: screen.veil, pixel });
  const items = createItems(root);
  const font = text.font(root, options.font);
  const words = createWords(root, font, air, items);
  const fire = createFire(root, air, items, weather);
  const bar = createBar(root, font, surface);

  let first = true;
  const seen = (look: Look, radius: number) =>
    createProp(air, items, pixel, {
      ...look,
      shown: () => first || items.shown(look.item, radius, 9.5, look.count),
    });

  const veil = passes.create(root, { color: screen.veil, camera: view, label: 'clouds' });
  veil.add(backdrop.overcast);
  const scene = passes.create(root, {
    color: screen.hdr,
    camera: view,
    shared: [screen.veil],
    label: 'page',
  });
  scene.add(
    backdrop.world,
    fire.streaks,
    seen(station, 7),
    seen(plane, 4),
    seen(kite, 6),
    seen(goose, 5),
    seen(frog, 5),
    seen(footer, 3),
    seen(header, 2),
    seen(banner, 3),
    words.set.drawing,
    fire.plasma,
    seen(cookie, 2),
    seen(milk, 6),
    fire.wave,
  );

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.4 } });
  const final = finish.create(root, {
    format: LDR,
    source: screen.hdr,
    tone: tone.aces,
    glow,
    settings: { vignette: 0.12, glowIntensity: 0.14 },
  });
  const smooth = post.fxaa(root, { format: surface.format, source: screen.ldr });
  await root.compile();

  const audio = root.add(createAudio());
  const state: Stirred = {
    splash: 0,
    footer: 0,
    banner: 0,
    float: 0,
    drift: 0,
    shake: 0,
    drop: 0,
    roll: 0,
  };
  /** Seconds that a button stays down. */
  const down = { footer: 0, banner: 0, float: 0 };
  let trip = 0;
  /** The hour that this trip began with. */
  let shown = values.hour;
  /** Seconds since the milk began to cover the page. */
  let poured = -1;
  let pouring = false;
  const ride = createRide({
    climb() {
      down.footer = 0.22;
      audio.click();
    },
    accept() {
      down.banner = 0.22;
      audio.crunch();
    },
    float() {
      down.float = 0.22;
      state.drift = 1;
      audio.click();
    },
    splash() {
      state.splash = 1e-3;
      state.shake = 1;
      poured = -0.72;
      pouring = true;
      bar.tell(`Preferences saved. ${readable(heightAt(ride.from))} in ${ride.took.toFixed(1)} s.`);
      audio.splash();
    },
    bump(speed) {
      state.shake = Math.min(speed * 0.2, 0.7);
      audio.bump(speed);
    },
  });
  if (options.page !== undefined) ride.at = options.page;

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      hour: { label: 'hour of the day', min: 5, max: 22, step: 0.1, live: true },
      haze: { min: 0.2, max: 8, step: 0.1 },
      gravity: { min: 0.1, max: 3, step: 0.1 },
      sound: {},
    },
    actions: {
      'back to top': () => {
        ride.touch();
        ride.climb();
      },
    },
  };

  const stage = { size: surface, ride, items, bar, layout: layOut(surface.width / surface.height) };
  const hands = createHands(stage, () => audio.wake());
  let shape = 0;
  /** Whether the words over the clouds are dark, as they are unless it is night. */
  let sunny = false;
  let time = 0;
  /** How much the read-out has grown for a climb, 0 to 1. */
  let rising = 0;
  /** Seconds since the page last said that it saved what the visitor chose. */
  let saved = 9;
  let sun = towardsSun(values.hour, surface.width / surface.height);
  /** What the air's tables were last baked for. */
  let hour = -1;
  let haze = -1;
  let eye = -1;

  return {
    settings,
    pointing: hands.pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.05);
      time += dt;
      saved += dt;
      const aspect = surface.width / surface.height;

      hands.show(dt);
      ride.gravity = values.gravity;
      if (options.page === undefined) ride.update(dt);
      // Time holds its breath as the cookie lands
      const slow = ride.mode === 'splash' ? 0.35 + 0.65 * Math.min(ride.since / 0.6, 1) : 1;
      if (ride.mode === 'splash') state.splash += dt * slow;
      state.shake *= Math.exp(-dt * 6);
      state.drift = Math.max(state.drift - dt / 3.2, 0);
      for (const name of ['footer', 'banner', 'float'] as const) {
        down[name] -= dt;
        state[name] += ((down[name] > 0 ? 1 : 0) - state[name]) * (1 - Math.exp(-dt * 34));
      }

      if (pouring) {
        const before = poured;
        poured += dt * slow;
        if (before < COVERED && poured >= COVERED) {
          // Behind the milk the page is put back at another hour, unless the visitor chose one
          if (values.hour === shown) {
            trip++;
            shown = HOURS[trip % HOURS.length]!;
            values.hour = shown;
          }
          state.splash = 0;
          ride.settle(WAVE - COVERED - 0.25);
          saved = 0;
        }
        if (poured > WAVE) pouring = false;
      }

      sun = towardsSun(values.hour, aspect);
      if (shape !== aspect || sunny !== sun.y > -0.02) {
        shape = aspect;
        sunny = sun.y > -0.02;
        stage.layout = layOut(aspect);
        words.write(wordsOf(stage.layout, sunny));
      }
      // On a tall page they would stand behind the fire
      words.veil(stage.layout.narrow ? ride.heat * ride.company : 0);
      place(items, stage.layout, ride, time, state);
      items.write();

      const middle = shiftAt(ride.at) + state.shake * 0.45 * Math.sin(time * 47);
      // The lens closes in on the glass over the last of the fall
      const { position: glass } = items.values[ITEMS.milk]!;
      const close = ride.landing;
      const zoom = 1 + (aspect < 0.9 ? 0.06 : 0.5) * close;
      const lens = mat4.perspective(FOV, aspect, 0.1, 2000);
      // and brings it nearer to the middle of the picture
      const across = glass.x / (-glass.z * TAN * aspect);
      const up = glass.y / (-glass.z * TAN);
      const lift = middle / (PAGE * TAN);
      const glassAt = across + ((aspect < 0.9 ? 0.24 : 0.05) - across) * close;
      lens[0]! *= zoom;
      lens[5]! *= zoom;
      lens[8] = zoom * across - glassAt;
      lens[9] = zoom * up - (up - lift) - close * 0.08;
      view.write(mat4.identity(), lens);
      pixel.write((2 * TAN) / surface.height / zoom);
      const metres = heightAt(ride.at);
      const climbing = ride.mode === 'climb' && ride.since < 10.6 ? 1 : 0;
      rising += (climbing - rising) * (1 - Math.exp(-dt * 6));

      air.place(sun, values.haze);
      air.raise(metres / 1000);
      clouds.drift(time);
      Object.assign(fire.values, {
        time,
        heat: ride.heat,
        speed: ride.speed,
        smoke:
          ride.falling >= 0
            ? ride.char *
              ease(7.6, 6.2, ride.at) *
              (0.4 + 0.6 * ease(0, 1.5, ride.at)) *
              ease(0.4, 0, state.splash)
            : 0,
        aspect,
        milk: poured,
        glass: (glassAt * aspect) / 2,
      });
      fire.write();
      Object.assign(bar.state, {
        time,
        heat: ride.heat,
        rise: rising,
        told: ease(0.45, 0.8, saved) * ease(2.9, 2.5, saved),
        at: ride.at,
        beyond: ride.speed > 0 ? Math.exp(-(((ride.at - 11.35) / 0.4) ** 2)) : 0,
        stretch: Math.min(Math.abs(ride.speed) / 6, 1),
      });
      hands.point(bar.state);
      bar.update(ride.at, `upsy.example/#${layerAt(metres)}`, readable(metres));
      audio.on = values.sound;
      audio.rush(ride.speed, Math.exp(-metres / 12_000), ride.heat);

      if (first) weather.bake(frame.encoder);
      const hazier = haze !== values.haze;
      const later = hazier || hour !== values.hour;
      if (later || eye !== metres) {
        const compute = frame.encoder.beginComputePass();
        if (hazier) air.bake(compute);
        if (later) air.light(compute);
        air.look(compute);
        compute.end();
      }
      ({ hour, haze } = values);
      eye = metres;
      veil.record(frame);
      scene.record(frame);
      glow.record(frame);
      final.record(frame, screen.ldr);
      smooth.record(frame, surface.view(frame));
      bar.record(frame);
      fire.drawn();
      first = false;
    },
  };
}
