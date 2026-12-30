// Round things: the parks' trees and the bug, all capsules with a radius at each end

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { LINE, type Building } from './city.ts';
import { INK, type Palette } from './palette.ts';
import { Shaded, SHOWS } from './towers.ts';
import { LIGHT, SHADE, type Air, type World } from './world.ts';

/** What a capsule is made of. */
export const SKIN = { leaf: 0, shell: 1, body: 2, eye: 3, pupil: 4, wrong: 5, right: 6 };

/** A capsule in floats: its end `a` and radius there, its end `b` and radius there, its skin,
 * and how much of its height it keeps. */
const FLOATS = 12;

/** The most capsules that move. */
const MOVING = 260;
/** Rings and segments of a capsule's sphere, an even number of rings. */
const RINGS = 10;
const SEGMENTS = 14;
const VERTICES = RINGS * SEGMENTS * 6;

/** Trees along each comment, a few to a word. */
function trees(city: readonly Building[]) {
  return city
    .filter(({ kind }) => kind === 'comment')
    .flatMap(({ text, column, row, aside }) =>
      Array.from({ length: Math.floor(text.length / 2) }, (_, i) => {
        const letter = text.charCodeAt(i * 2);
        const x = column + aside + 0.8 + i * 2;
        const z = (row + 0.3 + (letter % 5) * 0.1) * LINE;
        const tall = 1.5 + (letter % 7) * 0.4;
        const thick = 0.62 + (letter % 3) * 0.14;
        const [low, high] = [
          [x, tall * 0.7, z, thick],
          [x, tall + 1.3, z, thick * 0.45],
        ];
        return [...low, ...high, SKIN.leaf, 1, 0, 0];
      }),
    );
}

const Vertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** The normal seen along the capsule: to its side, up, and towards `b`. */
  local: d.vec3f,
  skin: d.u32,
});

export function createBeasts(
  root: TgpuRoot,
  world: TgpuUniform<typeof World>,
  palette: TgpuUniform<typeof Palette>,
  options: { readonly city: readonly Building[]; readonly air: Air },
) {
  const { air } = options;
  const still = trees(options.city);
  const count = still.length + MOVING;
  const capsules = root.createReadonly(d.arrayOf(d.vec4f, (count * FLOATS) / 4));
  const floats = new Float32Array(MOVING * FLOATS);
  let used = 0;
  /** Capsules up to the last one that casts a shadow. */
  let casting = 0;
  capsules.write(new Float32Array([...floats, ...still.flat()]));
  let planted = false;

  const at = (vertexIndex: number, instanceIndex: number) => {
    'use gpu';
    const a = capsules.$[instanceIndex * 3];
    const b = capsules.$[instanceIndex * 3 + 1];
    const skin = d.u32(capsules.$[instanceIndex * 3 + 2].x);
    const quad = std.intdiv(vertexIndex, 6);
    const k = vertexIndex % 6;
    const u = std.select(d.u32(0), d.u32(1), k === 1 || k === 3 || k === 4);
    const v = std.select(d.u32(0), d.u32(1), k === 2 || k === 4 || k === 5);
    const turn = (d.f32((quad % SEGMENTS) + u) / SEGMENTS) * Math.PI * 2;
    const tilt = (d.f32(std.intdiv(quad, SEGMENTS) + v) / RINGS) * Math.PI;
    const local = d.vec3f(
      std.sin(tilt) * std.cos(turn),
      std.sin(tilt) * std.sin(turn),
      -std.cos(tilt),
    );

    const between = b.xyz - a.xyz;
    const length = std.length(between);
    let axis = d.vec3f(0, 0, 1);
    if (length > 0.0001) axis = between / length;
    const upright = std.select(d.vec3f(0, 1, 0), d.vec3f(0, 0, 1), std.abs(axis.y) > 0.95);
    const side = std.normalize(std.cross(upright, axis));
    const up = std.cross(axis, side);
    const normal = side * local.x + up * local.y + axis * local.z;
    const end = std.select(a.xyz, b.xyz, local.z > 0);
    const thick = std.select(a.w, b.w, local.z > 0);
    let grown = d.f32(1);
    if (skin === SKIN.leaf) grown = std.smoothstep(0.45, 0.9, world.$.rise);
    const kept = capsules.$[instanceIndex * 3 + 2]!.y;
    const p = (end + normal * thick) * d.vec3f(1, grown * kept, 1);
    const shrunk = std.mix(d.vec3f(a.x, 0, a.z), p, grown);
    return Vertex({ position: cameras.toClip(shrunk), world: shrunk, normal, local, skin });
  };

  const drawing = (moving: () => number) => ({
    draw: (pass: {
      draw(vertices: number, instances: number, first?: number, firstInstance?: number): void;
    }) => {
      pass.draw(VERTICES, moving());
      if (planted) pass.draw(VERTICES, still.length, 0, MOVING);
    },
  });

  const solids = passes.drawing({
    Vertex,
    at,
    ...drawing(() => used),
    pixelOf: (v) => {
      'use gpu';
      const p = palette.$;
      const normal = std.normalize(v.normal);
      const look = std.normalize(cameras.current.$.position - v.world);
      const lit = std.saturate(std.dot(normal, LIGHT));
      const facing = std.saturate(std.dot(normal, look));
      const rim = std.pow(1 - facing, 3);
      let color = d.vec3f(p.inks[7]);
      let tone = 0.2 + 0.7 * lit;

      if (v.skin === SKIN.shell) {
        const q = std.normalize(v.local);
        color = d.vec3f(p.inks[INK.alarm]);
        tone = 0.5 + 0.5 * lit;
        // Seven spots, mirrored, and the seam its wings open at
        const m = d.vec3f(std.abs(q.x), q.y, q.z);
        let spot = std.dot(m, std.normalize(d.vec3f(0.62, 0.72, 0.42)));
        spot = std.max(spot, std.dot(m, std.normalize(d.vec3f(0.85, 0.35, -0.25))));
        spot = std.max(spot, std.dot(m, std.normalize(d.vec3f(0.42, 0.62, -0.72))));
        const dark = std.max(
          std.smoothstep(0.945, 0.96, spot),
          std.smoothstep(0.05, 0.035, m.x) * std.step(0, q.y),
        );
        tone = std.mix(tone, std.mix(0.03, 1, p.paper), dark);
        color = std.mix(color, p.inks[INK.plain]!, dark * p.paper);
        const shine = std.pow(std.saturate(std.dot(std.reflect(look * -1, normal), LIGHT)), 12);
        color = std.mix(color, d.vec3f(1), shine * 0.7);
        tone = std.max(tone, shine);
      } else if (v.skin === SKIN.body) {
        color = std.mix(p.inks[INK.plain]!, p.glow, 0.5 * (1 - p.paper));
        // Black on a dark page is no ink at all, and on a light one all of it
        tone = std.mix(0.2 + 0.8 * rim + 0.35 * lit, 0.95 - 0.5 * rim, p.paper);
        color = std.mix(color * 0.48, color, std.saturate(rim * 2.5 + p.paper));
      } else if (v.skin === SKIN.eye) {
        color = std.mix(p.inks[INK.plain], d.vec3f(1), 0.5);
        tone = std.mix(1, 0.04, p.paper);
      } else if (v.skin === SKIN.pupil) {
        color = p.inks[INK.plain]! * p.paper;
        tone = p.paper;
      } else if (v.skin === SKIN.wrong) {
        color = d.vec3f(p.inks[INK.alarm]);
        tone = 1;
      } else if (v.skin === SKIN.right) {
        color = d.vec3f(p.inks[INK.right]);
        tone = 1;
      }
      // Half the haze of the streets, as it is what to look at in them
      const plain = d.vec4f(color, tone);
      const shade = std.mix(plain, air.hazed(plain, v.world), 0.5);
      return Shaded({ color: shade, shows: d.u32(SHOWS.solid | SHOWS.beast) });
    },
  });

  const Shadow = d.struct({ position: d.vec4f, world: d.vec3f });
  const shadows = passes.drawing({
    Vertex: Shadow,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const corner = at(vertexIndex, instanceIndex);
      const p = corner.world;
      let cast = p.xz + SHADE * p.y;
      // Letters in the air cast none
      if (corner.skin >= SKIN.wrong) cast = d.vec2f(0);
      const flat = d.vec3f(cast.x, 0, cast.y);
      return Shadow({ position: cameras.toClip(flat), world: flat });
    },
    ...drawing(() => casting),
    cutout: (v) => {
      'use gpu';
      return air.offPage(v.world.xz);
    },
    pixelOf: (v) => {
      'use gpu';
      const shade = air.groundAt(v.world, d.f32(1));
      return Shaded({ color: shade, shows: d.u32(SHOWS.shadow) });
    },
    depthStencil: { depthCompare: 'always', depthWriteEnabled: false },
  });

  return {
    solids,
    shadows,
    /** Starts a frame's capsules, with the trees or, while the city is flat, without. */
    clear(withTrees: boolean) {
      used = 0;
      casting = 0;
      planted = withTrees;
    },
    /** Adds a capsule for this frame. */
    add(skin: number, a: readonly number[], thickA: number, b = a, thickB = thickA, kept = 1) {
      if (used === MOVING) return;
      const from = used * FLOATS;
      floats.set(a, from);
      floats[from + 3] = thickA;
      floats.set(b, from + 4);
      floats[from + 7] = thickB;
      floats[from + 8] = skin;
      floats[from + 9] = kept;
      used++;
      if (skin < SKIN.wrong) casting = used;
    },
    /** Uploads the frame's capsules. */
    flush() {
      if (used === 0) return;
      capsules.write(floats.subarray(0, used * FLOATS));
    },
  };
}

export type Beasts = ReturnType<typeof createBeasts>;
