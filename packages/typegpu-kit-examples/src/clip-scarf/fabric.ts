// How the silk looks: a finer mesh laid through the simulated nodes, and satin shading with
// anisotropic highlights, a second thread colour at grazing angles and light through the cloth

import { cameras, environment, passes, shading, type Scope } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass } from 'typegpu';
import { BOXERS, cutBoxers, wefts, type Prints } from './designs.ts';
import type { Rope } from './rope.ts';
import {
  alongOf,
  fromLead,
  fromTrail,
  HANGING,
  HANKS,
  PER_HANK,
  ROPE,
  SIDE,
  WIDTH,
} from './silk.ts';

/** Vertices along a side: one at each node and one between each pair. */
const FINE = SIDE * 2 - 1;
const PER_FINE = FINE * FINE;
const INDICES = (FINE - 1) ** 2 * 6;

/** How far small creases tilt the silk. */
const CREASED = 1.1;

const Woven = d.struct({
  /** World position, and the rope outside the slot beyond it. */
  place: d.vec4f,
  normal: d.vec3f,
  /** The thread's direction, along the print's x. */
  thread: d.vec3f,
});

/** Cubic B-spline weights at `t` past the second of four nodes, and their slope. */
const weigh = (t: number) => {
  'use gpu';
  const u = 1 - t;
  return (
    d.vec4f(u * u * u, 3 * t * t * t - 6 * t * t + 4, 3 * u * u * u - 6 * u * u + 4, t * t * t) / 6
  );
};

const slope = (t: number) => {
  'use gpu';
  const u = 1 - t;
  return d.vec4f(-u * u, t * (3 * t - 4), u * (4 - 3 * u), t * t) * 0.5;
};

/** A point on an overhand knot's cord, drawn tight. */
const cordAt = (t: number) => {
  'use gpu';
  return (
    d.vec3f(
      std.sin(t) + 2 * std.sin(2 * t),
      std.sin(3 * t) * -1.15,
      std.cos(t) - 2 * std.cos(2 * t),
    ) * 0.058
  );
};

export function createFabric(root: Scope, rope: Rope, prints: Prints) {
  const nodes = rope.now.as('readonly');
  const hanks = rope.hanks.as('readonly');
  const mesh = root.createBuffer(d.arrayOf(Woven, HANKS * PER_FINE)).$usage('storage');
  const meshOut = mesh.as('mutable');
  const meshIn = mesh.as('readonly');

  const indexData = new Uint32Array(INDICES);
  for (let y = 0, at = 0; y < FINE - 1; y++) {
    for (let x = 0; x < FINE - 1; x++) {
      const a = y * FINE + x;
      // Alternate diagonals keep folds from leaning one way
      const cells =
        (x + y) % 2 === 0
          ? [a, a + 1, a + FINE, a + 1, a + FINE + 1, a + FINE]
          : [a, a + 1, a + FINE + 1, a, a + FINE + 1, a + FINE];
      for (const index of cells) indexData[at++] = index;
    }
  }
  const indices = root.createBuffer(d.arrayOf(d.u32, INDICES)).$usage('index');
  indices.write(indexData);

  /** A node, mirrored past the hem so the surface reaches it. */
  const nodeAt = (first: number, x: number, y: number) => {
    'use gpu';
    const inside = std.clamp(d.vec2i(x, y), d.vec2i(0), d.vec2i(SIDE - 1));
    const p = nodes.$[first + inside.y * SIDE + inside.x].xyz;
    if (inside.x === x && inside.y === y) return d.vec3f(p);
    const back = inside * 2 - d.vec2i(x, y);
    return p * 2 - nodes.$[first + back.y * SIDE + back.x].xyz;
  };

  const weave = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= HANKS * PER_FINE) return;
    const slot = std.intdiv(gid.x, d.u32(PER_FINE));
    const hank = hanks.$[slot];
    const local = gid.x % PER_FINE;
    const fine = d.vec2u(local % FINE, std.intdiv(local, d.u32(FINE)));
    const rest = d.vec2f(fine) * (WIDTH / (FINE - 1));
    const out = hank.reach - alongOf(rest, hank.kind).x;
    if (hank.live === 0 || out < -0.4) {
      // Off the picture: a sleeve full of silk costs nothing to draw
      meshOut.$[gid.x] = Woven({
        place: d.vec4f(0, -40, 0, -1),
        normal: d.vec3f(),
        thread: d.vec3f(),
      });
      return;
    }
    const base = d.vec2i(d.i32(fine.x >>> 1), d.i32(fine.y >>> 1));
    const t = d.vec2f(d.f32(fine.x & 1), d.f32(fine.y & 1)) * 0.5;
    const wx = weigh(t.x);
    const wy = weigh(t.y);
    const sx = slope(t.x);
    const sy = slope(t.y);
    let p = d.vec3f();
    let across = d.vec3f();
    let down = d.vec3f();
    for (const j of std.range(4)) {
      for (const i of std.range(4)) {
        const q = nodeAt(d.i32(slot * PER_HANK), base.x + d.i32(i) - 1, base.y + d.i32(j) - 1);
        p += q * (wx[i] * wy[j]);
        across += q * (sx[i] * wy[j]);
        down += q * (wx[i] * sy[j]);
      }
    }
    const face = std.cross(down, across);
    meshOut.$[gid.x] = Woven({
      place: d.vec4f(p, out),
      normal: face / std.max(std.length(face), 1e-7),
      thread: across / std.max(std.length(across), 1e-6),
    });
  });
  const weaving = root.createComputePipeline({ compute: weave });

  const look = root.createUniform(d.struct({ sheen: d.f32 }), { sheen: 1 });
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 8,
  });
  const Vertex = d.struct({
    position: d.vec4f,
    world: d.vec3f,
    out: d.f32,
    normal: d.vec3f,
    thread: d.vec3f,
    uv: d.vec2f,
    hank: d.u32,
  });

  const silk = passes.drawing({
    label: 'silk',
    indices,
    Vertex,
    draw: (pass) => pass.drawIndexed(INDICES, HANKS),
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const woven = Woven(meshIn.$[instanceIndex * PER_FINE + vertexIndex]);
      const fine = d.vec2u(vertexIndex % FINE, std.intdiv(vertexIndex, d.u32(FINE)));
      return Vertex({
        position: cameras.toClip(woven.place.xyz),
        world: woven.place.xyz,
        out: woven.place.w,
        normal: woven.normal,
        thread: woven.thread,
        uv: d.vec2f(fine) / (FINE - 1),
        hank: instanceIndex,
      });
    },
    alphaToCoverage: true,
    cutout: (v) => {
      'use gpu';
      const hank = hanks.$[v.hank];
      if (v.out < 0) return true;
      if (hank.design === BOXERS && cutBoxers(v.uv) > 0.004) return true;
      if (hank.fade <= 0) return false;
      // The oldest silk comes apart in threads
      const grain = std.sin(v.uv.x * 190) * std.sin(v.uv.y * 190) * 0.25 + 0.5;
      const ragged = std.sin(v.uv.x * 9 + 2) * std.sin(v.uv.y * 8) * 0.2 + grain;
      return ragged < hank.fade * 1.5 - 0.25;
    },
    pixelOf: (v) => {
      'use gpu';
      const hank = hanks.$[v.hank];
      const eye = shading.pointAt(v.world, v.normal);
      const dx = std.dpdx(v.uv);
      const dy = std.dpdy(v.uv);
      const front = std.dot(eye.normal, eye.view) >= 0;
      let normal = d.vec3f(eye.normal);
      let uv = d.vec2f(v.uv);
      let ddx = d.vec2f(dx);
      let ddy = d.vec2f(dy);
      if (!front) {
        normal = eye.normal * -1;
        // Printed through, so it reads from either side
        if (hank.kind === HANGING) {
          uv = d.vec2f(1 - v.uv.x, v.uv.y);
          ddx = d.vec2f(-dx.x, dx.y);
          ddy = d.vec2f(-dy.x, dy.y);
        } else {
          uv = v.uv.yx;
          ddx = dx.yx;
          ddy = dy.yx;
        }
      }
      const print = std.textureSampleGrad(prints.sheets.$, smooth.$, uv, hank.design, ddx, ddy).rgb;

      // Gathers run out from the knots, finer than the nodes can fold
      const rest = v.uv * WIDTH;
      const thread = std.normalize(v.thread - normal * std.dot(v.thread, normal));
      const cross = std.cross(normal, thread);
      let tie = std.min(fromLead(rest, hank.kind), fromTrail(rest, hank.kind));
      tie = std.min(tie, v.out + 0.1);
      const gather = 1 - std.smoothstep(0.1, 1.25, tie);
      const pleat = std.sin(alongOf(rest, hank.kind).y * 34) * gather * 0.34;
      // And small creases all over, where pressed silk never lies quite flat
      const at = rest * 2.6 + d.vec2f(d.f32(hank.design) * 7.3, 0);
      const here = perlin2d.sample(at);
      const creased = d.vec2f(
        perlin2d.sample(at + d.vec2f(0.12, 0)) - here,
        perlin2d.sample(at + d.vec2f(0, 0.12)) - here,
      );
      normal = std.normalize(
        normal +
          (cross - thread) * (pleat * Math.SQRT1_2) -
          (thread * creased.x + cross * creased.y) * CREASED,
      );

      const toSun = shading.towardsSun();
      // Measured just off the cloth, so a single layer lets light through instead of shading itself
      const lit = shading.Point(eye);
      lit.normal = d.vec3f(toSun);
      lit.position = v.world + toSun * 0.05;
      const sun = shading.settings();
      const light = sun.sunColor * (sun.sunIntensity * shading.sunShare(lit));
      const facing = std.dot(normal, toSun);
      const seen = std.saturate(std.dot(normal, eye.view));
      const graze = (1 - seen) ** 3;

      // Shot silk: warp and weft in two colours
      const base = std.mix(print, wefts.$[hank.design], std.saturate(graze * 0.75));
      const wrapped = std.saturate((facing + 0.22) / 1.22);
      const through = std.saturate(-facing * 0.9 + 0.1);
      let color = base * light * wrapped + print * print * light * (through * 0.5);

      const half = std.normalize(toSun + eye.view);
      const along = std.dot(half, thread) / 0.4;
      const over = std.dot(half, cross) / 0.13;
      const height = std.saturate(std.dot(half, normal));
      const glint = std.exp((along * along + over * over) * (-2 / (1 + height)));
      const satin = std.mix(d.vec3f(1), base, 0.45) * look.$.sheen;
      color += satin * light * (glint * std.smoothstep(-0.05, 0.25, facing) * 0.46);

      let open = d.f32(1);
      if (shading.occlusion.$ !== null) open = shading.occlusion.$(v.world);
      const mirrored = std.reflect(eye.view * -1, normal);
      const sky = environment.reflection(mirrored, 0.42);
      color += base * environment.irradiance(normal) * (open * 0.85);
      color += satin * sky * ((0.05 + 0.5 * graze) * open);
      const cut = cutBoxers(v.uv);
      const edge = std.saturate(0.5 - cut / std.max(std.fwidth(cut), 1e-5));
      return d.vec4f(color, std.select(d.f32(1), edge, hank.design === BOXERS));
    },
  });

  const Tied = d.struct({
    position: d.vec4f,
    world: d.vec3f,
    normal: d.vec3f,
    /** The way round the cord. */
    round: d.vec3f,
    along: d.vec2f,
    hank: d.u32,
  });
  /** Steps along a knot's loop and round its cord. */
  const LOOP = 72;
  const ROUND = 10;
  const knots = passes.drawing({
    label: 'knots',
    Vertex: Tied,
    draw: (pass) => pass.draw(LOOP * ROUND * 6, ROPE),
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const hank = hanks.$[instanceIndex];
      const quad = std.intdiv(vertexIndex, d.u32(6));
      const corner = vertexIndex % 6;
      const right = d.u32(std.select(0, 1, corner === 1 || corner === 3 || corner === 4));
      const up = d.u32(std.select(0, 1, corner === 2 || corner === 4 || corner === 5));
      const t = (d.f32((quad % LOOP) + right) / LOOP) * Math.PI * 2;
      const turn = (d.f32(std.intdiv(quad, d.u32(LOOP)) + up) / ROUND) * Math.PI * 2;
      const at = cordAt(t);
      const ahead = std.normalize(cordAt(t + 0.02) - cordAt(t - 0.02));
      const side = std.normalize(std.cross(ahead, std.normalize(at + d.vec3f(0, 0.001, 0))));
      const out = std.cross(side, ahead);
      const normal = side * std.cos(turn) + out * std.sin(turn);
      const round = out * std.cos(turn) - side * std.sin(turn);
      const local = at + normal * (0.066 + 0.008 * std.sin(turn * 5 + t * 6));
      // Turned to lie along the rope
      let x = d.vec3f(hank.axis);
      const flat = std.length(x) < 0.5;
      if (flat) x = d.vec3f(1, 0, 0);
      const upright = std.abs(x.y) > 0.95;
      const z = std.normalize(
        std.cross(x, std.select(d.vec3f(0, 1, 0), d.vec3f(0, 0, 1), upright)),
      );
      const y = std.cross(z, x);
      const size = std.select(std.saturate(hank.reach * 4 + 0.4), 0, flat || hank.reach < 0);
      const world = hank.lead + (x * local.x + y * local.y + z * local.z) * size;
      return Tied({
        position: cameras.toClip(world),
        world,
        normal: x * normal.x + y * normal.y + z * normal.z,
        round: x * round.x + y * round.y + z * round.z,
        along: d.vec2f(t, turn),
        hank: instanceIndex,
      });
    },
    pixelOf: (v) => {
      'use gpu';
      // Half the cord is each handkerchief's corner
      const older = (v.hank + (ROPE - 1)) % ROPE;
      const mine = std.sin(v.along.x + 0.6) > 0;
      const design = std.select(hanks.$[older].design, hanks.$[v.hank].design, mine);
      const print = std.textureSampleLevel(
        prints.sheets.$,
        smooth.$,
        d.vec2f(0.5, 0.24),
        design,
        6,
      ).rgb;
      // Cloth twisted into a cord, its folds running round it
      const twist = v.along.y * 5 + v.along.x * 6;
      const crease = std.sin(twist);
      const folded = std.normalize(v.normal - v.round * (std.cos(twist) * 0.6));
      const point = shading.pointAt(v.world, folded);
      const lit = shading.Point(point);
      lit.position = v.world + shading.towardsSun() * 0.05;
      const sun = shading.settings();
      const light = sun.sunColor * (sun.sunIntensity * shading.sunShare(lit));
      const facing = std.dot(point.normal, shading.towardsSun());
      let color = print * light * std.saturate((facing + 0.2) / 1.2);
      const half = std.normalize(shading.towardsSun() + point.view);
      const glint = std.saturate(std.dot(half, point.normal)) ** 14;
      color += std.mix(d.vec3f(1), print, 0.4) * light * (glint * 0.22 * look.$.sheen);
      color += print * environment.irradiance(point.normal) * 0.7;
      return d.vec4f(color * (0.84 + 0.16 * crease), 1);
    },
  });

  return {
    silk,
    knots,
    look,
    /** Lays the mesh through the nodes, after the frame's steps. */
    weave(pass: TgpuComputePass) {
      weaving.with(pass).dispatchWorkgroups(Math.ceil((HANKS * PER_FINE) / 64));
    },
  };
}
export type Fabric = ReturnType<typeof createFabric>;
