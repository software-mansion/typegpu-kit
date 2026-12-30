// The traveller's scarf: a chain of links in the wind of the record, stepped on the CPU, drawn as
// a ribbon

import { cameras, clock, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { vec3n } from 'wgpu-matrix';
import { PAPER, RED } from './stage.ts';

type V3 = [number, number, number];

const LINKS = 20;
/** World units: the scarf's length, and its half-width at the neck. */
const LENGTH = 0.18;
const WIDTH = 0.0047;
const LINK = LENGTH / LINKS;
/** Rows of the ribbon between two links. */
const ROWS = 4;
const STEP = 1 / 120;
const PASSES = 8;
/** How fast the air carries the cloth along, a second, its speed at pace 1, and its weight. */
const AIR = { drag: 9, speed: 0.75, weight: 2.3 };
/** Gusts across the wind: strength, and turns a second and along the scarf. */
const GUST = { strength: 3.4, beat: 8.5, along: 0.62 };

export function createScarf(root: TgpuRoot) {
  const chain = root.createReadonly(d.arrayOf(d.vec3f, LINKS + 1));
  const points: V3[] = Array.from({ length: LINKS + 1 }, () => [0, 0, 0]);
  const before: V3[] = points.map(() => [0, 0, 0]);
  const sim = clock.fixedStep({ step: STEP });
  const written = points.map(() => d.vec3f());
  const gap = vec3n.create();
  let hung = false;
  let time = 0;

  const step = (wind: V3) => {
    time += STEP;
    const strong = Math.hypot(...wind);
    for (let i = 1; i <= LINKS; i++) {
      const [at, was] = [points[i]!, before[i]!];
      const wave = time * GUST.beat - i * GUST.along;
      const gust = GUST.strength * Math.min(strong, 1) * (0.35 + i / LINKS);
      const pushed = [
        Math.sin(wave * 0.83) * gust * 0.5,
        Math.sin(wave) * gust - (AIR.weight * 2 * i) / LINKS,
        Math.cos(wave * 0.7) * gust * 0.4,
      ];
      for (let n = 0; n < 3; n++) {
        const speed = (at[n]! - was[n]!) / STEP;
        const pull = (wind[n]! * AIR.speed - speed) * AIR.drag + pushed[n]!;
        was[n] = at[n]!;
        at[n] = at[n]! + (speed + pull * STEP) * STEP;
      }
    }
    for (let k = 0; k < PASSES; k++) {
      for (let i = 1; i <= LINKS; i++) {
        const [from, to] = [points[i - 1]!, points[i]!];
        vec3n.sub(to, from, gap);
        const long = Math.max(vec3n.length(gap), 1e-6);
        const fix = (long - LINK) / long;
        // The neck does not move, so its link takes the whole correction
        const share = i === 1 ? 0 : 0.5;
        vec3n.addScaled(from, gap, fix * share, from);
        vec3n.addScaled(to, gap, -fix * (1 - share), to);
      }
    }
  };

  /** The middle of the ribbon `t` along it, on a curve through the links. */
  const middle = (t: number) => {
    'use gpu';
    const at = std.clamp(t, 0, 0.9999) * LINKS;
    const i = d.i32(std.floor(at));
    const f = std.fract(at);
    const a = chain.$[std.max(i - 1, 0)]!;
    const b = chain.$[i]!;
    const c = chain.$[i + 1]!;
    const e = chain.$[std.min(i + 2, LINKS)]!;
    const bend = a * 2 - b * 5 + c * 4 - e;
    return b + ((c - a) * f + bend * (f * f) + ((b - c) * 3 + e - a) * (f * f * f)) * 0.5;
  };

  const Ribbon = d.struct({ position: d.vec4f, across: d.vec2f });
  const drawing = passes.drawing({
    label: 'scarf',
    Vertex: Ribbon,
    primitive: { topology: 'triangle-strip' },
    at: (vertexIndex) => {
      'use gpu';
      const t = d.f32(vertexIndex >>> 1) / (LINKS * ROWS);
      const v = d.f32(vertexIndex & 1) * 2 - 1;
      const at = middle(t);
      const along = middle(t + 0.02) - middle(t - 0.02);
      // Turned to the eye, so that it always reads as cloth and not as a string
      const side = std.normalize(std.cross(along, cameras.current.$.position - at));
      const world = at + side * (v * WIDTH * (0.8 + 0.75 * t));
      return Ribbon({ position: cameras.toClip(world), across: d.vec2f(t, v) });
    },
    // Two tails
    cutout: ({ across }) => {
      'use gpu';
      return across.x > 0.88 + Math.abs(across.y) * 0.12;
    },
    pixelOf: ({ across }) => {
      'use gpu';
      const seam = std.saturate((Math.abs(across.y) - 1) / std.fwidth(across.y) + 2.1);
      return d.vec4f(std.mix(RED, PAPER, seam), 1);
    },
    draw: (pass) => pass.draw((LINKS * ROWS + 1) * 2),
  });

  return {
    drawing,

    /** Moves the neck to `neck` and lets `wind` blow for `dt` seconds, 1 long at pace 1. */
    update(dt: number, neck: V3, wind: V3) {
      if (!hung) {
        points.forEach((point, i) => {
          vec3n.addScaled(neck, wind, i * LINK, point);
          vec3n.copy(point, before[i]!);
        });
        hung = true;
      }
      const steps = sim.update(dt);
      const held = points[0]!;
      const from = [...held];
      for (let k = 1; k <= steps; k++) {
        vec3n.lerp(from, neck, k / steps, held);
        step(wind);
      }
      vec3n.copy(neck, held);
      points.forEach((point, i) => vec3n.copy(point, written[i]!));
      chain.write(written);
    },
  };
}
