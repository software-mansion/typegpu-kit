import { passes, shading } from '@typegpu/kit';
import * as cameras from '@typegpu/kit/cameras';
import { srgbToLinear } from '@typegpu/color';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Duvet } from './duvet.ts';
import { ROWS_OF_PAGE, type Page } from './page.ts';
import { ACROSS, ALONG, CELL, LAYER, LENGTH, NAME, PATCHES, SPACING, WIDTH } from './layout.ts';

/** Drawn vertices per particle along each side of the duvet. */
const FINER = 2;
const COLS = (ACROSS - 1) * FINER + 1;
const ROWS = (ALONG - 1) * FINER + 1;
const SHEET = COLS * ROWS;
const FINE = SPACING / FINER;
const GROUP = 64;
const GROUPS = Math.ceil((SHEET * 2) / GROUP);
const INDICES = (COLS - 1) * (ROWS - 1) * 6;
/** Metres between lines of stitching. */
const ROW = CELL * SPACING;
/** Puckers along the stitching: height, spacing, and how far they run out from it, in metres. */
const PUCKER = { high: 0.0042, apart: 0.052, run: 0.05 };
/** Radius of the piping round the hem, and points round it. */
const PIPING = 0.0125;
const ROUND = 8;
const HEMS = 2 * (COLS - 1) + 2 * (ROWS - 1);
const PIPING_INDICES = HEMS * ROUND * 6;

const paint = (r: number, g: number, b: number) => srgbToLinear(d.vec3f(r, g, b));
const COTTON = paint(0.93, 0.87, 0.785);
const GINGHAM = paint(0.36, 0.53, 0.76);
const THREAD = paint(0.8, 0.66, 0.52);
const CORAL = paint(0.88, 0.2, 0.12);
const BUTTER = paint(0.96, 0.64, 0.16);
const INDIGO = paint(0.15, 0.24, 0.5);
const COCOA = paint(0.3, 0.16, 0.12);

/** The page's share of height that the name of the morning takes. */
const NAME_ROWS = ROWS_OF_PAGE.label[1] - ROWS_OF_PAGE.label[0];

const Fabric = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** Metres on the fabric from its corner at the pillow, on the left. */
  cloth: d.vec2f,
  /** 1 on the lining. */
  lining: d.f32,
  /** How the surface curves: above 0 in a crease. */
  crease: d.f32,
});

/** A point on the duvet with the directions a hand on it takes. */
const Spot = d.struct({ at: d.vec3f, along: d.vec3f, back: d.vec3f });

export type Quilt = ReturnType<typeof createQuilt>;

/** Distance from `at` to a rounded patch, in metres. */
const patchAt = (at: d.v2f, patch: d.v4f) => {
  'use gpu';
  const round = d.f32(0.085);
  const q = std.abs(at - patch.xy) - patch.zw + round;
  return std.length(std.max(q, d.vec2f())) + std.min(std.max(q.x, q.y), 0) - round;
};
const patchOf = (p: (typeof PATCHES)[keyof typeof PATCHES]) => d.vec4f(p.x, p.y, p.halfX, p.halfY);
const SNOOZE = patchOf(PATCHES.snooze);
const STOP = patchOf(PATCHES.stop);

/** Cubic B-spline weights at `t` past the second of four points. */
const weights = (t: number) => {
  'use gpu';
  const s = 1 - t;
  return (
    d.vec4f(s * s * s, 3 * t * t * t - 6 * t * t + 4, 3 * s * s * s - 6 * s * s + 4, t * t * t) / 6
  );
};

/** Height of the puckers the thread pulls into the fabric. */
const puckers = (cloth: d.v2f) => {
  'use gpu';
  const cell = cloth / ROW;
  const off = (0.5 - std.abs(std.fract(cell) - 0.5)) * ROW;
  const wander = perlin2d.sample(cloth * 9) * 2.4;
  const waves = std.sin((cloth.yx / PUCKER.apart) * (Math.PI * 2) + wander + cell.yx * 2.1);
  const reach = std.smoothstep(d.vec2f(), d.vec2f(0.012), off) * std.exp(off * (-1 / PUCKER.run));
  return std.dot(waves, reach) * PUCKER.high;
};

/** A woven thread pattern, faded where threads are finer than pixels. */
const weave = (cloth: d.v2f) => {
  'use gpu';
  const at = cloth * 420;
  const seen = std.saturate(1.4 - std.length(std.fwidth(at)) * 0.9);
  const over = std.sin(at.x * Math.PI) * std.sin(at.y * Math.PI);
  return over * seen;
};

/** Dashes of thread along a line `off` metres away, `along` metres down it. */
const stitches = (off: number, along: number, soft: number) => {
  'use gpu';
  const dash = std.abs(std.fract(along / 0.021) - 0.5) * 0.021;
  const ends = std.smoothstep(0.0075 + soft * 0.5, 0.0075 - soft * 0.5, dash);
  return std.smoothstep(0.0022 + soft, 0.0022 - soft * 0.3, std.abs(off)) * ends;
};

/** The vertex of the hem `k` steps round it from the corner at the pillow, on the left. */
const hemAt = (k: number) => {
  'use gpu';
  const at = k % HEMS;
  if (at < COLS - 1) return d.vec2i(d.i32(at), 0);
  if (at < COLS + ROWS - 2) return d.vec2i(COLS - 1, d.i32(at - (COLS - 1)));
  if (at < 2 * COLS + ROWS - 3) {
    return d.vec2i(d.i32(2 * COLS + ROWS - 3 - at), ROWS - 1);
  }
  return d.vec2i(0, d.i32(HEMS - at));
};

/** Draws the duvet's two layers and its piping, smoothed from the simulated particles. */
export function createQuilt(root: TgpuRoot, duvet: Duvet, page: Page['ink']) {
  const spots = root.createBuffer(d.arrayOf(d.vec4f, SHEET * 2)).$usage('storage');
  const turns = root.createBuffer(d.arrayOf(d.vec4f, SHEET * 2)).$usage('storage');
  const spotsRW = spots.as('mutable');
  const spotsIn = spots.as('readonly');
  const turnsRW = turns.as('mutable');
  const turnsIn = turns.as('readonly');
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  /** How far each patch is pressed in, from 0 to 1. */
  const pressed = root.createUniform(d.vec2f);

  const particle = (i: number, j: number, layer: number) => {
    'use gpu';
    const x = d.u32(std.clamp(i, 0, ACROSS - 1));
    const y = d.u32(std.clamp(j, 0, ALONG - 1));
    return duvet.points.$[d.u32(layer) * LAYER + y * ACROSS + x].xyz;
  };

  const place = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SHEET * 2) return;
    const layer = d.u32(gid.x >= SHEET);
    const flat = gid.x % SHEET;
    const at = d.vec2u(flat % COLS, std.intdiv(flat, COLS));
    const base = d.vec2i(at / FINER);
    const part = d.vec2f(at % FINER) / FINER;
    const wx = weights(part.x);
    const wy = weights(part.y);
    let p = d.vec3f();
    for (const y of tgpu.unroll(std.range(4))) {
      let line = d.vec3f();
      for (const x of tgpu.unroll(std.range(4))) {
        line += particle(base.x + x - 1, base.y + y - 1, layer) * wx[x];
      }
      p += line * wy[y];
    }
    const across = particle(base.x + 1, base.y, layer) - particle(base.x - 1, base.y, layer);
    const down = particle(base.x, base.y + 1, layer) - particle(base.x, base.y - 1, layer);
    const normal = std.cross(down, across);
    const side = std.select(d.f32(-1), d.f32(1), layer === 0);
    const lift = puckers(d.vec2f(at) * FINE) * side;
    spotsRW.$[gid.x] = d.vec4f(
      p + normal * (lift / std.max(std.length(normal), 1e-9)),
      d.f32(layer),
    );
  });

  const spot = (x: number, y: number, layer: number) => {
    'use gpu';
    return spotsIn.$[
      d.u32(layer) * SHEET +
        d.u32(std.clamp(y, 0, ROWS - 1)) * COLS +
        d.u32(std.clamp(x, 0, COLS - 1))
    ].xyz;
  };

  const turn = tgpu.computeFn({
    workgroupSize: [GROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SHEET * 2) return;
    const layer = d.u32(gid.x >= SHEET);
    const flat = gid.x % SHEET;
    const x = d.i32(flat % COLS);
    const y = d.i32(std.intdiv(flat, COLS));
    const across = spot(x + 1, y, layer) - spot(x - 1, y, layer);
    const down = spot(x, y + 1, layer) - spot(x, y - 1, layer);
    const side = std.select(d.f32(-1), d.f32(1), layer === 0);
    const raw = std.cross(down, across) * side;
    const normal = raw / std.max(std.length(raw), 1e-9);
    // How far the neighbours a few steps out rise over the tangent plane
    const here = spot(x, y, layer);
    const round =
      spot(x + 4, y, layer) + spot(x - 4, y, layer) + spot(x, y + 4, layer) + spot(x, y - 4, layer);
    const crease = std.dot(round * 0.25 - here, normal) / (FINE * 4);
    turnsRW.$[gid.x] = d.vec4f(normal, crease);
  });

  const placing = root.createComputePipeline({ compute: place });
  const turning = root.createComputePipeline({ compute: turn });

  const indices = root.createBuffer(d.arrayOf(d.u32, INDICES), (buffer) => {
    const list = new Uint32Array(INDICES);
    let k = 0;
    for (let y = 0; y < ROWS - 1; y++) {
      for (let x = 0; x < COLS - 1; x++) {
        const a = y * COLS + x;
        const b = a + COLS;
        list.set([a, b, a + 1, a + 1, b, b + 1], k);
        k += 6;
      }
    }
    buffer.write(list.buffer);
  });
  const sheetIndices = indices.$usage('index');

  const pixelOf = (vertex: d.Infer<typeof Fabric>) => {
    'use gpu';
    const cloth = vertex.cloth;
    const soft = std.length(std.fwidth(cloth)) * 0.6;
    const slopeX = std.dpdx(cloth);
    const slopeY = std.dpdy(cloth);
    const eye = std.normalize(cameras.current.$.position - vertex.world);
    let normal = std.normalize(vertex.normal);
    // A layer seen from its inside has slipped through the other one, so it draws as that one
    const inside = std.dot(normal, eye) < -0.08;
    normal = std.select(normal, std.neg(normal), inside);
    const lining = std.select(vertex.lining, 1 - vertex.lining, inside) > 0.5;
    const thread = weave(cloth);

    const cell = std.fract(cloth / ROW + 0.5) - 0.5;
    const off = std.abs(cell) * ROW;
    const seam = std.min(off.x, off.y);
    let color = COTTON * (1 + perlin2d.sample(cloth * 2.3) * 0.035);
    let rough = d.f32(0.82);
    let sewn = d.f32(0);

    if (lining) {
      const bands = std.smoothstep(
        d.vec2f(0.25) - soft * 9,
        d.vec2f(0.25) + soft * 9,
        std.abs(std.fract(cloth * 9) - 0.5),
      );
      color = std.mix(COTTON, GINGHAM, (bands.x + bands.y) * 0.5);
    } else {
      sewn = std.max(stitches(off.x, cloth.y, soft), stitches(off.y, cloth.x, soft));
      const snooze = patchAt(cloth, SNOOZE);
      const stop = patchAt(cloth, STOP);
      const patch = std.min(snooze, stop);
      const isStop = stop < snooze;
      // The shadow the patch's thickness leaves on the cotton
      color *= 1 - 0.35 * std.smoothstep(0.02, 0, patch);
      const cover = std.smoothstep(soft * 0.5, -soft * 0.5, patch);
      const dye = std.select(BUTTER, CORAL, isStop);
      const ink = std.select(COCOA, COTTON, isStop);
      const middle = std.select(SNOOZE.xy, STOP.xy, isStop);
      const local = (cloth - middle) / d.vec2f(0.8, 0.31) + 0.5;
      const uv = d.vec2f(
        local.x,
        (local.y + std.select(d.f32(0), d.f32(1), isStop)) * ROWS_OF_PAGE.snooze[1],
      );
      const inked = std.textureSampleGrad(
        page.$,
        smooth.$,
        uv,
        slopeX * d.vec2f(1 / 0.8, ROWS_OF_PAGE.snooze[1] / 0.31),
        slopeY * d.vec2f(1 / 0.8, ROWS_OF_PAGE.snooze[1] / 0.31),
      ).x;
      const within = std.saturate(std.sign(0.5 - std.abs(local.y - 0.5)));
      const push = std.select(pressed.$.x, pressed.$.y, isStop);
      // Satin stitch runs across the letters
      const satin = 0.93 + 0.07 * std.sin(cloth.x * 900) * std.saturate(1.2 - soft * 900);
      let felt = dye * (1 + thread * 0.1) * (1 - push * 0.18);
      const border = stitches(patch + 0.02, cloth.x + cloth.y, soft);
      felt = std.mix(felt, std.mix(dye, COTTON, 0.65), border * 0.9);
      felt = std.mix(felt, ink * satin, inked * within);
      color = std.mix(color, felt, cover);
      sewn *= 1 - cover;
      // The name of the morning, embroidered straight onto the cotton
      const name = (cloth - d.vec2f(NAME.x, NAME.y)) / d.vec2f(NAME.width, NAME.height) + 0.5;
      const row = d.vec2f(1 / NAME.width, NAME_ROWS / NAME.height);
      const written = std.textureSampleGrad(
        page.$,
        smooth.$,
        d.vec2f(name.x, ROWS_OF_PAGE.label[0] + name.y * NAME_ROWS),
        slopeX * row,
        slopeY * row,
      ).x;
      const inName = std.all(std.gt(name, d.vec2f())) && std.all(std.lt(name, d.vec2f(1)));
      const floss = written * std.select(d.f32(0), d.f32(0.94), inName);
      color = std.mix(color, INDIGO * satin, floss);
      sewn *= 1 - floss;
      rough = std.mix(rough, 0.7, cover);
    }
    color = std.mix(color, THREAD, sewn * 0.75);
    // Creases gather shade, and light that has bounced between folds comes back warmer
    const deep = std.saturate(vertex.crease * 2.2 + 0.06 * std.smoothstep(0.02, 0, seam));
    const open = 1 - deep * 0.62;
    color *= std.mix(d.vec3f(1), d.vec3f(1, 0.9, 0.8), deep);
    normal = std.normalize(normal + eye * (thread * 0.02));

    const point = shading.pointAt(vertex.world, normal);
    const material = shading.Material();
    material.color = d.vec3f(color);
    material.roughness = rough;
    material.occlusion = open;
    let lit = shading.shade(material, point);
    // Fuzz catches light at grazing angles, and filled cotton lets some light through its edges
    const graze = std.pow(1 - std.saturate(std.dot(normal, eye)), 4);
    const env = shading.settings();
    const sun = shading.towardsSun();
    const wrap = std.saturate(std.dot(normal, sun) * 0.5 + 0.5);
    lit += color * env.skyTop * (graze * 0.35 * env.skyIntensity * open);
    lit += color * env.sunColor * (env.sunIntensity * wrap * wrap * 0.05 * open);
    return d.vec4f(lit, 1);
  };

  const sheet = passes.drawing({
    label: 'duvet',
    Vertex: Fabric,
    indices: sheetIndices,
    draw: (pass) => pass.drawIndexed(INDICES, 2),
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const k = instanceIndex * SHEET + vertexIndex;
      const world = spotsIn.$[k];
      const turned = turnsIn.$[k];
      return Fabric({
        position: cameras.toClip(world.xyz),
        world: world.xyz,
        normal: turned.xyz,
        cloth: d.vec2f(d.f32(vertexIndex % COLS), d.f32(std.intdiv(vertexIndex, COLS))) * FINE,
        lining: d.f32(instanceIndex),
        crease: turned.w,
      });
    },
    pixelOf,
  });

  const hemSpot = (k: number) => {
    'use gpu';
    const at = hemAt(k);
    return (spot(at.x, at.y, 0) + spot(at.x, at.y, 1)) * 0.5;
  };

  const Cord = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f });
  const CORNERS = tgpu.const(d.arrayOf(d.vec2u, 6), [
    d.vec2u(0, 0),
    d.vec2u(1, 0),
    d.vec2u(0, 1),
    d.vec2u(0, 1),
    d.vec2u(1, 0),
    d.vec2u(1, 1),
  ]);
  const piping = passes.drawing({
    label: 'piping',
    Vertex: Cord,
    draw: (pass) => pass.draw(PIPING_INDICES),
    at: (vertexIndex) => {
      'use gpu';
      const quad = std.intdiv(vertexIndex, 6);
      const corner = CORNERS.$[vertexIndex % 6];
      const k = std.intdiv(quad, ROUND) + corner.x;
      const angle = (d.f32((quad % ROUND) + corner.y) / ROUND) * Math.PI * 2;
      const middle = hemSpot(k + HEMS);
      const along = std.normalize(hemSpot(k + HEMS + 1) - hemSpot(k + HEMS - 1) + 1e-6);
      const at = hemAt(k);
      const up = turnsIn.$[d.u32(at.y) * COLS + d.u32(at.x)].xyz;
      const side = std.normalize(std.cross(along, up) + 1e-6);
      const over = std.cross(side, along);
      const normal = side * std.cos(angle) + over * std.sin(angle);
      const world = middle + normal * PIPING;
      return Cord({ position: cameras.toClip(world), world, normal });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const point = shading.pointAt(vertex.world, vertex.normal);
      const material = shading.Material();
      material.color = d.vec3f(GINGHAM);
      material.roughness = 0.7;
      material.occlusion = 0.9;
      return d.vec4f(shading.shade(material, point), 1);
    },
  });

  /** The fabric's frame at a drawn vertex of the top layer: along it towards the feet, and out. */
  const frameAt = (vertex: number) => {
    'use gpu';
    const x = d.i32(vertex % COLS);
    const y = d.i32(std.intdiv(vertex, COLS));
    const down = spot(x, y + 3, 0) - spot(x, y - 3, 0);
    return Spot({
      at: spot(x, y, 0),
      along: std.normalize(down + d.vec3f(0, 0, 1e-6)),
      back: turnsIn.$[vertex].xyz,
    });
  };

  return {
    drawings: [sheet, piping],
    pressed,
    frameAt,

    /** Smooths the particles into the drawn surface, after the simulation's last step. */
    skin(pass: TgpuComputePass) {
      placing.with(pass).dispatchWorkgroups(GROUPS);
      turning.with(pass).dispatchWorkgroups(GROUPS);
    },
  };
}

/** The particle, and the drawn vertex, nearest a point on the fabric, in metres. */
export const particleAt = (x: number, y: number) =>
  Math.round((std.clamp(y, 0, LENGTH) / LENGTH) * (ALONG - 1)) * ACROSS +
  Math.round((std.clamp(x, 0, WIDTH) / WIDTH) * (ACROSS - 1));
export const vertexAt = (x: number, y: number) =>
  Math.round((std.clamp(y, 0, LENGTH) / LENGTH) * (ROWS - 1)) * COLS +
  Math.round((std.clamp(x, 0, WIDTH) / WIDTH) * (COLS - 1));
