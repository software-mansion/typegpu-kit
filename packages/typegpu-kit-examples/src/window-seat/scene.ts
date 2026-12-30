import {
  bloom,
  cameras,
  finish,
  post,
  targets,
  text,
  tone,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import { mat4 } from 'wgpu-matrix';
import type { Settings } from '../settings.ts';
import { createAtmosphere, WINDOWS } from './atmosphere.ts';
import { createSounds } from './audio.ts';
import { createRoom } from './cabin.ts';
import { createFittings } from './fittings.ts';
import { createFlight } from './flight.ts';
import { createLightning } from './lightning.ts';
import { createPicture } from './picture.ts';
import { createShades } from './shades.ts';
import { createSigns } from './signs.ts';
import { createTouch } from './touch.ts';
import { createMeter, DAWN, DUSK, ENGINE, OFFERS, STORM, SUNSET, sunOf } from './views.ts';
import { createWeather } from './weather.ts';

const HDR = 'rgba16float';
const LDR = 'rgba8unorm';
/** Vertical field of view in radians: a long-ish lens, as product shots use. */
const FOV = 0.56;
/** Height of the view a metre away. */
const LENS = 2 * Math.tan(FOV / 2);
/** Size of the clouds' own picture beside the screen's. */
const CLOUD_SCALE = 0.7;
/** Metres of wall a letter of the sign needs, with some room at the ends. */
const LETTER = 0.053;
/** Kilometres a second past the clouds, faster than life so they move. */
const SPEED = 0.9;
/** Degrees the sunset's sun sinks once it is sold. */
const SINK = 2.2;
/** Where the guest sits each time the shade opens: out on the wing, near, and at the glass. */
const SEATS = [
  { seat: [0, -0.36, -7.4], size: 0.78 },
  { seat: [0, -0.36, -1.9], size: 0.95 },
  { seat: [-0.02, -0.31, -0.42], size: 0.68 },
] as const;

/** Puts back the depth and colour AgX holds off, over its smooth roll into white. */
const grade = (color: d.v3f) => {
  'use gpu';
  const deep = std.mix(color, color * color * (3 - color * 2), 0.55);
  const grey = std.dot(deep, d.vec3f(0.2126, 0.7152, 0.0722));
  return std.max(std.mix(d.vec3f(grey), deep, 1.24), d.vec3f());
};

export interface SceneOptions {
  /** The signs' font. */
  readonly font: Baked;
}

/** A cabin wall whose windows are for sale, each with an atmosphere of its own behind the shade. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const screen = targets.create(root, surface, {
    clouds: { format: HDR, sampled: true, scale: CLOUD_SCALE },
    hdr: { format: HDR, sampled: true },
    ldr: { format: LDR, sampled: true },
  });
  const values = {
    /** Hours the suns are moved by. */
    sun: 0,
    lamps: 0.65,
    haze: 1,
    frost: 0.35,
    sound: true,
  };

  const camera = cameras.custom(root);
  const air = createAtmosphere(root);
  const meter = createMeter(root, air);
  const weather = createWeather(root, air);
  const signs = createSigns(root, text.font(root, options.font));
  const room = createRoom(root, meter, signs, weather.sample);
  const fittings = createFittings(root);
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const picture = createPicture(root, {
    air,
    meter,
    weather,
    room,
    fittings,
    camera,
    format: HDR,
    clouds: (uv) => {
      'use gpu';
      // Taps a texel apart weigh the march's 2 × 2 dither evenly wherever they fall
      const texel = 1 / d.vec2f(std.textureDimensions(screen.clouds.$));
      const a = texel * 0.5;
      const b = d.vec2f(a.x, -a.y);
      return (
        (std.textureSampleLevel(screen.clouds.$, linear.$, uv + a, 0) +
          std.textureSampleLevel(screen.clouds.$, linear.$, uv - a, 0) +
          std.textureSampleLevel(screen.clouds.$, linear.$, uv + b, 0) +
          std.textureSampleLevel(screen.clouds.$, linear.$, uv - b, 0)) *
        0.25
      );
    },
    shared: [screen.clouds, signs.ink],
  });

  const sounds = createSounds();
  const shades = createShades((_, opened, force) => sounds.click(opened, force));
  const lightning = createLightning(() => {
    if (shades.openness(STORM) > 0.3) sounds.thunder();
  });
  const flight = createFlight(shades, sounds, lightning.strike);
  const touch = createTouch({
    camera,
    shades,
    flight,
    sounds,
    aspect: () => surface.width / surface.height,
  });

  const glow = bloom.create(root, { source: screen.hdr, settings: { threshold: 1.1, knee: 0.6 } });
  const final = finish.create(root, {
    format: LDR,
    source: screen.hdr,
    glow,
    tone: tone.agx,
    grade,
    settings: { vignette: 0.32, glowIntensity: 0.12 },
  });
  const smoothed = post.fxaa(root, { format: surface.format, source: screen.ldr });
  await root.compile();

  const projection = mat4.create();
  const look = mat4.create();
  const aim = () => {
    const { shot } = flight;
    const away = shot.height / LENS;
    mat4.perspective(FOV, surface.width / surface.height, 0.05, 60, projection);
    mat4.lookAt(
      [shot.x - Math.sin(shot.yaw) * away, shot.y - 0.02, Math.cos(shot.yaw) * away],
      [shot.x, shot.y, 0],
      [0, 1, 0],
      look,
    );
    camera.write(look, projection);
  };

  let flown = 0;
  let baked = false;
  let sunsMoved = true;
  let shownSun = values.sun;
  let shownSink = 0;
  /** What the eye has grown used to. */
  let used = 0.1;

  /** Degrees the sun of window `index` stands over the horizontal by now. */
  const heightOf = (index: number) =>
    OFFERS[index]!.height + values.sun * 9 - (index === SUNSET ? flight.sunk * SINK : 0);

  /** Metres along the plane the eye's line through window `index` runs for each metre out. */
  const slopeOf = (index: number) => {
    const { shot } = flight;
    return (flight.windowX(index) - shot.x) / (shot.height / LENS) + Math.tan(shot.yaw);
  };

  /** Where along the plane something `away` metres out shows in window `index`. */
  const inView = (index: number, away: number, share: number) =>
    Math.min(Math.max(slopeOf(index) * away * share, -1), 6);

  const writeViews = () => {
    const roll = flight.roll.value;
    const heading = flight.heading.value;
    const [cr, sr, ch, sh] = [Math.cos(roll), Math.sin(roll), Math.cos(heading), Math.sin(heading)];
    // The plane rolls about the cabin's length, then turns about up
    const right = d.vec3f(ch, 0, -sh);
    const up = d.vec3f(sh * sr, cr, ch * sr);
    const back = d.vec3f(sh * cr, -sr, ch * cr);
    const { flash, count } = lightning;
    // A bolt stands in the middle of the storm's window, a little to a side
    const slope = slopeOf(STORM) + (((count * 0.618) % 1) - 0.5) * 0.05;
    const bolt = [(right.x * slope - back.x) / (back.z - right.z * slope), count] as const;
    meter.views.write(
      OFFERS.map((offer, i) => {
        const sun = sunOf(heightOf(i), offer.azimuth);
        const dot = (a: d.v3f) => a.x * sun[0] + a.y * sun[1] + a.z * sun[2];
        return {
          right,
          up,
          back,
          edge: shades.all[i]!.edge,
          key: offer.key,
          flash: i === STORM ? flash : 0,
          sun,
          sunIn: [dot(right), dot(up), dot(back)] as const,
          x: flight.windowX(i),
          haze: offer.haze,
          glow: offer.glow,
          gain: offer.gain,
          deck: offer.deck,
          travel: [flown + i * 31, i * 17] as const,
          shed: offer.shed ?? ([0, 0, 0] as const),
          bolt,
        };
      }),
    );
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      sun: { label: 'sun', min: -1, max: 2, step: 0.01 },
      lamps: { label: 'cabin lights', min: 0, max: 1.5, step: 0.01 },
      haze: { label: 'cabin haze', min: 0, max: 3, step: 0.01 },
      frost: { min: 0, max: 1.6, step: 0.01 },
      sound: {},
    },
    write() {
      sunsMoved ||= values.sun !== shownSun;
      sounds.on = values.sound;
    },
  };

  return {
    settings,
    pointing: touch.pointing,

    frame(frame: Frame) {
      const { dt } = frame;
      touch.update(dt);
      shades.update(dt);
      flight.update(dt, surface);
      flown += dt * SPEED;
      aim();
      lightning.update(dt, flight.handled);
      writeViews();

      const lit = shades.all.reduce((sum, _, i) => sum + shades.openness(i) / WINDOWS, 0);
      const seat = SEATS[flight.stage]!;
      const t = flight.time;
      // The guest shuffles along the wing to stay in its window, and the engine hangs in the other
      const wing = inView(DUSK, 5, 1);
      const along = inView(DUSK, -seat.seat[2], 1) + seat.seat[0];
      fittings.guest.write({
        seat: [along, seat.seat[1], seat.seat[2]],
        size: seat.size,
        gaze: touch.gaze(),
        blink: Math.max(0, 1 - Math.abs((t % 3.7) - 3.55) * 12),
        wave: flight.stage === 0 ? 0.5 - 0.5 * Math.cos(Math.min((t % 6) * 1.5, Math.PI * 2)) : 0.9,
        swing: Math.sin(t * 9),
        wing: flight.stage === 0 ? along + 0.2 : wing + 4,
        engine: inView(ENGINE, 4.4, 0.85) + 0.1,
        fan: -t * 9,
      });
      room.cabin.write({
        split: flight.parted.x,
        slides: flight.parted.slides,
        last: flight.parted.last,
        signX: flight.shot.x,
        signScale: Math.min(
          1,
          (flight.shot.height * surface.width) / surface.height / (flight.words.length * LETTER),
        ),
        pixel: flight.shot.height / surface.height,
        lamps: values.lamps,
        time: t,
        frost: values.frost,
        // One shaft fills a cabin; six would only fog it
        haze: values.haze * (1 - 0.55 * lit),
        sold: flight.sold,
        blink: flight.blink,
        drawingX: flight.drawingX,
        drawing: flight.drawing,
      });
      signs.say(flight.words);
      for (let i = 0; i < WINDOWS; i++) signs.price(i, `$${flight.price(i)}`);
      signs.record(frame);
      const running = Math.max(...shades.all.map((shade) => Math.abs(shade.speed)));
      sounds.update(running, lit, flight.handled);

      // The eye opens in the dark and closes a moment after the gold comes in
      let bright = 0.16;
      for (let i = 0; i < WINDOWS; i++)
        bright += shades.openness(i) * OFFERS[i]!.key * (i === DAWN ? 0.7 : 0.35);
      used += (bright - used) * (1 - Math.exp(-dt * (bright > used ? 1.7 : 1.1)));
      final.settings.patch({ exposure: 1.1 / Math.pow(used / 0.16, 0.42) });

      if (sunsMoved || shownSink !== flight.sunk) {
        const compute = frame.encoder.beginComputePass();
        if (!baked) {
          air.bake(compute);
          weather.bake(compute);
          baked = true;
        }
        air.airs.write(OFFERS.map((o, i) => ({ sun: sunOf(heightOf(i), 0)[1], haze: o.haze })));
        air.record(compute);
        meter.record(compute);
        compute.end();
        sunsMoved = false;
        shownSun = values.sun;
        shownSink = flight.sunk;
      }

      const low = frame.encoder.beginRenderPass({ colorAttachments: { view: screen.clouds.view } });
      picture.drawClouds(low);
      low.end();
      const main = frame.encoder.beginRenderPass({ colorAttachments: { view: screen.hdr.view } });
      picture.drawCabin(main);
      main.end();
      glow.record(frame);
      final.record(frame, screen.ldr);
      smoothed.record(frame, surface.view(frame));
    },

    destroy: () => sounds.destroy(),
  };
}
