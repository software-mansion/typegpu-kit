import { cameras, passes } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuReadonly, type TgpuUniform } from 'typegpu';
import type { Module } from './board.ts';
import { CARD, FLAPS, PITCH, type Reel } from './reel.ts';

/** World units a card is thick. */
const THICK = 0.02;
/** Vertices of a module: its face, the falling card and the card's lower edge. */
const QUAD = 6;
const VERTICES = QUAD * 3;
/** Seconds a landed card keeps rattling, and how far it bounces off the stack in radians. */
const RATTLE = 0.26;
const BOUNCE = 0.34;

/** Towards the board's lamps, a row of floodlights above and before it, and the hall's windows. */
const LAMP = d.vec3f(0.12, 0.74, 0.66);
const WINDOW = d.vec3f(-0.8, 0.12, 0.58);
const LAMP_LIGHT = d.vec3f(1.5, 1.36, 1.14);
const WINDOW_LIGHT = d.vec3f(0.16, 0.3, 0.42);

const CARDBOARD = d.vec3f(0.021, 0.022, 0.025);
const CREAM_INK = d.vec3f(0.94, 0.84, 0.64);
const AMBER_INK = d.vec3f(1, 0.34, 0.012);

/** What a card is seen by. */
export const Look = d.struct({
  size: d.vec2u,
  /** How much a falling card flashes as it catches the lamps. */
  flash: d.f32,
});

const Corner = d.struct({
  position: d.vec4f,
  /** Where it is on the module, from its middle, as printed. */
  at: d.vec2f,
  world: d.vec3f,
  normal: d.vec3f,
  which: d.u32,
  part: d.u32,
  /** The falling card's angle, and that of the module above. */
  angle: d.f32,
  above: d.f32,
});

const FACES = 0;
const FALLING = 1;
const EDGE = 2;

/** A surface under the lamps and the windows, with a glint of the lamps as strong as `sheen`. */
const lit = (surface: d.v3f, normal: d.v3f, eye: d.v3f, sheen: number) => {
  'use gpu';
  const lamp = std.normalize(LAMP);
  const pane = std.normalize(WINDOW);
  const diffuse =
    LAMP_LIGHT * std.saturate(std.dot(normal, lamp)) +
    WINDOW_LIGHT * std.saturate(std.dot(normal, pane)) +
    0.1;
  const glint = std.pow(std.saturate(std.dot(normal, std.normalize(lamp + eye))), 26);
  return surface * diffuse + LAMP_LIGHT * glint * sheen;
};

/** The board's modules as geometry: a face with two cards, and the card that falls over them. */
export function createFlaps(
  reel: Reel,
  modules: TgpuReadonly<d.WgslArray<typeof Module>>,
  look: TgpuUniform<typeof Look>,
  /** How many modules the board has now. */
  count: () => number,
) {
  /** The falling card's angle from the upper stack, 0, to the lower one, half a turn. */
  const angleOf = (index: number) => {
    'use gpu';
    const m = modules.$[index];
    if (m.fall > 0) {
      // It tips over slowly and slams
      return std.max(Math.PI * std.pow(m.fall, 1.55), std.min(m.lift, 0.8));
    }
    if (m.rest < RATTLE) {
      const t = m.rest / RATTLE;
      return Math.PI - BOUNCE * std.abs(std.sin(t * Math.PI * 2)) * (1 - t) * (1 - t);
    }
    return m.lift;
  };

  const cornerAt = (vertexIndex: number, index: number) => {
    'use gpu';
    const size = look.$.size;
    const part = std.intdiv(vertexIndex, QUAD);
    const k = vertexIndex % QUAD;
    // Two triangles: 0 1 2 and 2 1 3
    const corner = std.select(k, 5 - k, k > 2) + std.select(d.u32(0), d.u32(1), k > 2);
    const unit = d.vec2f(d.f32(corner & 1), d.f32((corner >>> 1) & 1));
    const cell = d.vec2f(d.f32(index % size.x), d.f32(std.intdiv(index, size.x)));
    const middle = (cell + 0.5 - d.vec2f(size) / 2) * d.vec2f(PITCH.x, -PITCH.y);
    const angle = angleOf(index);
    let above = d.f32(0);
    if (index >= size.x) above = angleOf(index - size.x);

    let printed = (unit - 0.5) * PITCH;
    let world = d.vec3f(middle + printed, 0);
    let normal = d.vec3f(0, 0, 1);
    if (part !== FACES) {
      const s = std.sin(angle);
      const c = std.cos(angle);
      const long = CARD.y;
      const x = (unit.x * 2 - 1) * CARD.x;
      // The card stands on the hinge, half its thickness either side
      if (part === FALLING) {
        printed = d.vec2f(x, unit.y * long);
        normal = d.vec3f(0, -s, c);
      } else {
        printed = d.vec2f(x, long);
        normal = d.vec3f(0, c, s);
      }
      const facing = std.select(d.f32(1), d.f32(-1), angle > Math.PI / 2);
      const depth = std.select(facing * THICK * 0.5, (unit.y - 0.5) * THICK, part === EDGE);
      const up = printed.y;
      world = d.vec3f(middle.x + x, middle.y + up * c - depth * s, 0.018 + up * s + depth * c);
      if (angle < 0.01) world = d.vec3f(middle, 0);
    }
    return Corner({
      position: cameras.toClip(world),
      at: printed,
      world,
      normal,
      which: index,
      part,
      angle,
      above,
    });
  };

  /** A card's surface, unlit: board and ink, which run together as a reel hurries past. */
  const printedAt = (
    flap: number,
    at: d.v2f,
    pixel: number,
    half: number,
    blur: number,
    called: boolean,
  ) => {
    'use gpu';
    randf.seed2(d.vec2f(d.f32(flap) * 0.13, half));
    const worn = 0.75 + 0.5 * randf.sample();
    const ink = std.mix(
      reel.coverage(flap, at, pixel),
      std.select(d.f32(0.13), d.f32(0.36), called),
      blur,
    );
    const amber = called && (reel.inkOf(flap) === 2 || blur > 0.3);
    const tone = std.select(CREAM_INK, AMBER_INK, amber);
    return std.mix(CARDBOARD * worn, tone * (0.88 + 0.12 * worn), ink);
  };

  return passes.drawing({
    label: 'flaps',
    draw: (pass) => {
      pass.draw(VERTICES, count());
    },
    Vertex: Corner,
    at: cornerAt,
    interpolate: { angle: 'flat', above: 'flat', normal: 'flat' },
    pixelOf: (v) => {
      'use gpu';
      const step = std.fwidth(v.world);
      const pixel = std.max(std.length(step) * 0.62, 1e-4);
      const eye = std.normalize(cameras.current.$.position - v.world);
      const m = modules.$[v.which];
      const next = (m.flap + 1) % FLAPS;
      randf.seed2(d.vec2f(d.f32(v.which) * 0.017, d.f32(m.flap) * 0.09));
      const wobble = (d.vec2f(randf.sample(), randf.sample()) - 0.5) * 0.05;
      // Detail finer than a pixel fades instead of shimmering
      const fine = std.saturate(1.3 - pixel * 16);

      // An open shutter smears the flaps of a reel with far to go
      const ahead = std.max(d.f32((m.goal + FLAPS - m.flap) % FLAPS), m.stir);
      // An amber flap that only passes by is over before it is seen, unless more follow
      const called = reel.inkOf(m.goal) === 2;
      const blur = std.smoothstep(1.5, 5, ahead) * std.mix(0.85, 0.6, fine);

      if (v.part === EDGE) {
        const side = d.vec3f(0.16, 0.15, 0.13) * (0.3 + 0.7 * fine);
        return d.vec4f(lit(side, v.normal, eye, d.f32(0)), 1);
      }
      if (v.part === FALLING) {
        const over = v.angle > Math.PI / 2;
        let surface = d.vec3f();
        let normal = d.vec3f(v.normal);
        if (over) {
          let flap = next;
          if (m.fall === 0) flap = m.flap;
          surface = printedAt(flap, d.vec2f(v.at.x, -v.at.y), pixel, 1, blur, called);
          normal *= -1;
        } else {
          surface = printedAt(m.flap, v.at, pixel, 0, blur, called);
        }
        // Air under the card: the faster it moves the more it catches the lamps
        const air = std.sin(v.angle) * std.mix(0.3, 1, std.smoothstep(0, CARD.y, std.abs(v.at.y)));
        return d.vec4f(
          lit(surface, normal, eye, 0.05 + look.$.flash * air * (0.2 + 0.35 * fine)),
          1,
        );
      }

      // The module's face: the frame, and the two cards at rest in it
      randf.seed2(d.vec2f(d.f32(v.which) * 0.031, 0.71));
      const own = d.vec3f(randf.sample(), randf.sample(), randf.sample());
      // No two were hung quite alike
      const at = v.at + d.vec2f(own.x - 0.5, own.y - 0.5) * 0.014 * fine;
      const upper = at.y > 0;
      const q = std.abs(at) - CARD;
      const outside = std.max(q.x, q.y);
      let flap = m.flap;
      if (upper && v.angle > 0.01 && v.angle < Math.PI / 2 + 1.6 && m.fall > 0) flap = next;
      if (upper && m.fall === 0 && m.lift > 0.01) flap = next;
      if (!upper && m.fall === 0 && m.rest < RATTLE) flap = (m.flap + FLAPS - 1) % FLAPS;
      let surface = printedAt(flap, at, pixel, std.select(d.f32(1), d.f32(0), upper), blur, called);

      // Lamps from above: the hinge shades the lower card, the frame the upper
      const under = std.select(
        std.saturate(0.62 - at.y * 1.6),
        std.saturate(1.12 - at.y * 0.7),
        upper,
      );
      let light = std.mix(d.f32(0.86), under, 0.35 + 0.65 * fine) * (0.8 + 0.4 * own.z);
      // Handling has worn the corners and edges of the cards
      randf.seed2(std.floor(at * 34) * 0.07 + own.xy);
      const rubbed = std.smoothstep(-0.035, -0.004, outside) * randf.sample() * fine;
      surface += d.vec3f(0.05, 0.047, 0.04) * rubbed * (0.3 + own.x);
      // The falling card's shadow, in this module and from the one above
      const slope = LAMP.y / LAMP.z;
      const tip = CARD.y * (std.cos(v.angle) - std.sin(v.angle) * slope);
      const tipAbove = 1 + CARD.y * (std.cos(v.above) - std.sin(v.above) * slope);
      const soft = 0.03 + 0.09 * std.sin(v.angle) + pixel;
      let shade = d.f32(0);
      if (v.angle > 0.03 && v.angle < 3.1) {
        shade = std.smoothstep(tip - soft, tip + soft, at.y) * std.step(at.y, 0);
        if (upper)
          shade =
            std.smoothstep(0, 0.35, at.y + 0.12 - v.angle * 0.2) * std.step(v.angle, 1.2) * 0.4;
      }
      shade = std.max(
        shade,
        std.smoothstep(tipAbove - 0.05, tipAbove + 0.05, at.y) * std.step(tipAbove, 0.5),
      );
      light *= 1 - 0.78 * shade;

      const normal = std.normalize(d.vec3f(wobble.x, wobble.y + 0.02, 1));
      let color = lit(surface * light, normal, eye, 0.012 * light);
      // The gap round the cards and at the hinge, and the pins that hold them
      const gap = std.saturate(outside / pixel + 0.5);
      const frame = d.vec3f(0.006, 0.0065, 0.008);
      color = std.mix(color, frame, gap);
      const lip = std.saturate(1 - std.abs(at.y + CARD.y + 0.02) / 0.014) * fine;
      color += d.vec3f(0.03, 0.032, 0.036) * lip * gap;
      const hinge = std.saturate((0.011 - std.abs(at.y)) / pixel + 0.5);
      color *= 1 - hinge * (0.35 + 0.6 * fine);
      const pin = std.max(std.abs(std.abs(at.x) - CARD.x + 0.006) - 0.02, std.abs(at.y) - 0.055);
      const pins = std.saturate(-pin / pixel + 0.5) * fine;
      color = std.mix(color, d.vec3f(0.055, 0.055, 0.06) * (1 + at.y * 9), pins);
      return d.vec4f(color, 1);
    },
  });
}
