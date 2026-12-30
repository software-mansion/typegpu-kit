// Draws the washing as cloth: light through thin cotton, dark hems and seams, sheen and water

import { cameras, passes, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { CUT, outlineOf, PIECES } from './pieces.ts';
import { DIGIT, digitsOf, type Prints } from './prints.ts';
import { DOTS, SCARF, SCARF_AT, SOCK_AT } from './stitches.ts';
import type { Pattern } from './tailor.ts';
import type { Washing } from './washing.ts';

const Corner = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  uv: d.vec2f,
  piece: d.u32,
  side: d.f32,
});

const Look = d.struct({
  width: d.align(16, d.f32),
  height: d.f32,
  thin: d.f32,
  cut: d.u32,
  /** 1 soaked, 0 dry. */
  wet: d.f32,
  sewn: d.f32,
  /** On a jersey, its two digits, then how far each stands from the middle. */
  digits: d.vec4f,
});

export function createFabric(
  root: TgpuRoot,
  options: { cloth: Cloth; pattern: Pattern; prints: Prints; washing: Washing },
) {
  const { cloth, pattern, prints, washing } = options;
  const indices = root
    .createBuffer(d.arrayOf(d.u32, pattern.indices.length), [...pattern.indices])
    .$usage('index');
  const looks = root.createUniform(d.arrayOf(Look, PIECES.length));
  const seconds = root.createUniform(d.f32);
  /** Turns the sock's spinner has made, or -1 when pairing failed. */
  const spinner = root.createUniform(d.f32);
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 8,
  });
  const dyes = prints.dye.output.createView(d.texture2dArray());
  const figures = prints.digits.output.createView(d.texture2dArray());
  const { points, normals, knots } = cloth;

  const cornerAt = (vertexIndex: number) => {
    'use gpu';
    const world = points.$[vertexIndex].xyz;
    const n = normals.$[vertexIndex].xyz;
    return Corner({
      position: cameras.toClip(world),
      world,
      normal: n,
      uv: knots.$[vertexIndex].uv,
      piece: knots.$[vertexIndex].piece,
      side: knots.$[vertexIndex].side,
    });
  };

  const outlineAt = (uv: d.v2f, piece: number, side: number) => {
    'use gpu';
    const look = looks.$[piece];
    const back = std.select(d.f32(0), d.f32(1), side < -0.5);
    return outlineOf(look.cut, uv.x, uv.y, look.width, look.height, back);
  };

  const isCut = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    return outlineAt(corner.uv, corner.piece, corner.side) > 0;
  };

  /** The stitches that light up in turn: the sock's spinner and the scarf's typing dots. */
  const glint = (uv: d.v2f, cut: number) => {
    'use gpu';
    if (cut === CUT.sock) {
      const p = (uv - d.vec2f(SOCK_AT.u, SOCK_AT.v - 0.105)) / 0.082;
      const cell = std.floor(p * 5.4) + 0.5;
      if (spinner.$ < 0) {
        // A cross, two stitches thick
        const wide = std.max(std.abs(cell.x), std.abs(cell.y));
        const off = std.abs(std.abs(cell.x) - std.abs(cell.y));
        return d.vec2f(std.step(off, 1.1) * std.step(wide, 4.6), 1);
      }
      const ring = std.length(cell) / 5.4;
      const on = std.step(0.66, ring) * std.step(ring, 1.06);
      const turn = std.fract(std.atan2(cell.y, cell.x) / (Math.PI * 2) + spinner.$);
      return d.vec2f(on, std.floor(turn * 8) / 8);
    }
    if (cut === CUT.scarf) {
      const from = (DOTS - SCARF.columns / 2) * SCARF_AT.stitch;
      const at = (uv.x - from) / (SCARF_AT.stitch * 8);
      const dot = std.floor(at);
      const cell = std.floor(
        d.vec2f((std.fract(at) - 0.5) * 8, (uv.y - SCARF_AT.v) / SCARF_AT.stitch + 10),
      );
      const on = std.step(std.length(cell + 0.5), 2.3) * std.step(0, at) * std.step(at, 5);
      return d.vec2f(on, std.saturate(std.sin(seconds.$ * 5 - dot * 0.9)));
    }
    return d.vec2f();
  };

  const clothOf = (corner: d.Infer<typeof Corner>) => {
    'use gpu';
    const look = Look(looks.$[corner.piece]);
    const uv = corner.uv;
    const off = outlineAt(uv, corner.piece, corner.side);
    const soft = std.max(std.fwidth(off), 1e-5);
    const coverage = std.saturate(0.5 - off / soft);
    const view = cameras.towards(cameras.current.$, corner.world);
    let n = std.normalize(corner.normal);
    const front = std.dot(n, view);
    n *= std.select(d.f32(-1), d.f32(1), front > 0);
    // Printed on both sides, so a message reads from behind too; only the sock has a left and a right
    const flipped =
      std.select(front < 0, corner.side < 0, look.sewn > 0.5) && look.cut !== CUT.sock;
    const print = d.vec2f(uv.x * std.select(d.f32(1), d.f32(-1), flipped), uv.y);
    const at = d.vec2f(print.x / look.width + 0.5, -print.y / look.height);
    const dyed = std.textureSample(dyes.$, smooth.$, at, corner.piece);
    let dye = d.vec3f(dyed.xyz);
    const across = std.dpdx(print);
    const downward = std.dpdy(print);
    if (look.cut === CUT.jersey) {
      const size = d.vec2f(DIGIT.width, -DIGIT.height);
      const right = print.x > (look.digits.z + look.digits.w) * 0.5;
      const digit = std.select(look.digits.x, look.digits.y, right);
      const from = d.vec2f(std.select(look.digits.z, look.digits.w, right), DIGIT.v);
      const on = (print - from) / size + 0.5;
      const figure = std.textureSampleGrad(
        figures.$,
        smooth.$,
        on,
        d.i32(digit),
        across / size,
        downward / size,
      );
      dye = dye * (1 - figure.w) + figure.xyz;
    }
    let thick = dyed.w;

    const lit = glint(print, look.cut);
    dye = std.mix(dye, d.vec3f(1, 0.86, 0.62) * (0.18 + lit.y * 1.1), lit.x * 0.92);

    // A hem folded over, and the seam that sews it
    const inside = -off;
    const hem = 1 - std.smoothstep(0.015 - soft, 0.015 + soft, inside);
    const seam = std.saturate(1 - std.abs(inside - 0.0165) / (0.0022 + soft));
    const sewn = std.saturate(std.sin((uv.x + uv.y) * 520) * 2 + 0.6);
    const plain = std.select(d.f32(1), d.f32(0), look.cut === CUT.scarf);
    thick += (hem * 0.55 + seam * 0.25) * plain;

    // Threads thicker and thinner than the next, as in linen
    const slub =
      perlin2d.sample(d.vec2f(uv.x * 14, uv.y * 330)) +
      perlin2d.sample(d.vec2f(uv.x * 330, uv.y * 14 + 40));
    const near = std.saturate(1.2 - soft * 260);
    const weave = 1 + slub * 0.17 * near;

    // Washing dries from the line down, and drips from its hem
    const damp = 1 - look.wet * 1.35;
    const down = -uv.y / look.height + perlin2d.sample(uv * 6) * 0.08;
    const wet = std.smoothstep(damp - 0.12, damp + 0.12, down) * std.step(0.001, look.wet);

    const env = shading.settings();
    const sunward = shading.towardsSun();
    const facing = std.dot(n, sunward);
    // Look for shade past the other layer of the same piece
    const point = shading.pointAt(corner.world + sunward * (0.05 + 0.13 * look.sewn), sunward);
    const sun = env.sunColor * (env.sunIntensity * shading.sunShare(point));

    const albedo = dye * (weave * std.mix(1, 0.5, wet)) * (1 - seam * plain * sewn * 0.3);
    const behind = std.select(d.f32(1), d.f32(0.62), look.sewn > 0.5 && inside > 0.02);
    // Light that crosses a fold slantwise meets more thread, which is what draws the folds
    const slant = 1 / std.max(std.abs(facing), 0.25);
    const through =
      look.thin * std.exp(-thick * 3.2 - (slant - 1.05) * 0.9) * behind * std.mix(1, 1.15, wet);
    // Cotton scatters what passes, so it glows wherever the sun is behind it, most towards the sun
    const past = std.saturate(-facing * 0.85 + 0.15);
    const straight = std.saturate(-std.dot(view, sunward));
    const glow = past * past * (0.125 + 0.42 * straight ** 26);
    const stained = albedo * (0.25 + 0.75 * albedo) * 1.15;
    let light = stained * sun * (through * glow * weave);
    light += albedo * sun * (std.saturate(facing) * 0.42);

    const up = n.y * 0.5 + 0.5;
    const sky = std.mix(env.skyBottom, env.skyTop, up) * env.skyIntensity;
    const other = std.mix(env.skyBottom, env.skyTop, 1 - up) * env.skyIntensity;
    light += albedo * (sky * 0.8 + other * (through * 0.55));

    const rim = 1 - std.abs(front);
    light += (albedo * 0.5 + 0.12) * sky * (rim ** 4 * 0.8);
    const half = std.normalize(sunward + view);
    const gloss = std.saturate(std.dot(n, half));
    light += sun * (wet * (gloss ** 40 * 0.3 + rim ** 3 * 0.05));
    light += sky * (wet * (0.05 + rim ** 3 * 0.5));

    return d.vec4f(light, coverage);
  };

  const shape = {
    Vertex: Corner,
    at: cornerAt,
    indices,
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    interpolate: { piece: 'flat', side: 'flat' },
    draw: (pass: { drawIndexed(count: number): void }) => pass.drawIndexed(pattern.indices.length),
  } as const;

  return {
    seconds,
    drawing: passes.drawing({ ...shape, pixelOf: clothOf, alphaToCoverage: true, label: 'cloth' }),
    /** What casts the shadow: the same cloth, cut out of the depth alone. */
    caster: passes.drawing({ ...shape, cutout: isCut, only: 'depth', label: 'cloth shadow' }),
    write(time: number, turns: number) {
      seconds.write(time);
      spinner.write(turns < 0 ? -1 : turns % 1);
      looks.write(
        PIECES.map(({ width, height, thin, cut, layers }, i) => ({
          width,
          height,
          thin,
          cut,
          wet: washing.garments[i]!.wet,
          sewn: layers - 1,
          digits: d.vec4f(...digitsOf(washing.garments[i]!.calls)),
        })),
      );
    },
  };
}
