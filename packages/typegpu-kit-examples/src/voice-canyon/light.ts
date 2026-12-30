// Sunlight on the canyon: over the bubble and the chat round it, how high each point must stand to
// see the sun, and how much sky it sees

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { bubble, CELL, CELLS, HALF } from './layout.ts';
import type { Relief } from './relief.ts';

/** The part of the chat the shadows can reach, in world units, and the map's texels. */
const REGION = { x: -11.5, z: -7.4, wide: 17.5, deep: 10 };
const MAP = { x: 896, z: 512 };
const WORKGROUP = 8;
const LONGEST = 6.5;
const SKY = { turns: 10, steps: 6, reach: 0.9 };

export const Sun = d.struct({
  /** Towards the sun. */
  direction: d.vec3f,
  color: d.vec3f,
  sky: d.vec3f,
  /** The light the rock throws on itself. */
  bounce: d.vec3f,
  /** Where the storm hangs, and how much of the sun it takes. */
  cloud: d.vec4f,
  /** Steps the shadows take towards the sun. */
  steps: d.f32,
  /** 0 for a flat, unlit chat, 1 for the desert. */
  desert: d.f32,
});

export function createLight(root: TgpuRoot, relief: Relief) {
  const { ground } = relief;
  const sun = root.createUniform(Sun);
  const map = root
    .createTexture({ size: [MAP.x, MAP.z], format: 'rgba16float' })
    .$usage('storage', 'sampled');
  const store = map.createView(d.textureStorage2d('rgba16float', 'write-only'));
  const shade = map.createView(d.texture2d(d.f32));
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  /** Height of the ground at `p`, the chat's 0 outside the bubble. */
  const heightAt = (p: d.v2f) => {
    'use gpu';
    const at = (p + HALF) / CELL - 0.5;
    if (at.x < 0 || at.y < 0 || at.x > CELLS.x - 1.01 || at.y > CELLS.z - 1.01 || bubble(p) > 0) {
      return d.f32(0);
    }
    const cell = std.floor(at);
    const t = at - cell;
    const index = d.u32(cell.y) * CELLS.x + d.u32(cell.x);
    return std.mix(
      std.mix(ground.$[index], ground.$[index + 1], t.x),
      std.mix(ground.$[index + CELLS.x], ground.$[index + CELLS.x + 1], t.x),
      t.y,
    );
  };

  const cast = tgpu.computeFn({
    workgroupSize: [WORKGROUP, WORKGROUP],
    in: { gid: d.builtin.globalInvocationId },
  })(function castShade({ gid }) {
    'use gpu';
    const uv = (d.vec2f(gid.xy) + 0.5) / d.vec2f(MAP.x, MAP.z);
    const p = d.vec2f(REGION.x, REGION.z) + uv * d.vec2f(REGION.wide, REGION.deep);
    const here = heightAt(p);

    // The horizon towards the sun, as the height a point here must reach to see over it
    const flat = std.normalize(sun.$.direction.xz);
    const climb = sun.$.direction.y / std.max(std.length(sun.$.direction.xz), 1e-3);
    let needed = d.f32(-1);
    let distance = d.f32(0);
    for (let i = d.u32(1); i <= d.u32(sun.$.steps); i++) {
      const t = d.f32(i) / sun.$.steps;
      const far = 0.02 + LONGEST * t;
      const over = heightAt(p + flat * far) - far * climb;
      if (over > needed) {
        needed = over;
        distance = far;
      }
    }

    // Between two steps the ray may enter the block: where it does, its shadow has a clean edge
    if (distance > 0) {
      let outside = distance - LONGEST / sun.$.steps;
      let inside = distance;
      for (let i = 0; i < 5; i++) {
        const far = (outside + inside) / 2;
        const over = heightAt(p + flat * far) - far * climb;
        if (over > needed) {
          needed = over;
          inside = far;
        } else {
          outside = far;
        }
      }
    }

    // The sky a point on the ground sees, from the horizon in each direction
    let open = d.f32(0);
    for (let i = d.u32(0); i < SKY.turns; i++) {
      const angle = ((d.f32(i) + 0.5) / SKY.turns) * (2 * Math.PI);
      const way = d.vec2f(std.cos(angle), std.sin(angle));
      let steepest = d.f32(0);
      for (let k = d.u32(1); k <= SKY.steps; k++) {
        const far = SKY.reach * std.pow(d.f32(k) / SKY.steps, 1.7);
        steepest = std.max(steepest, (heightAt(p + way * far) - here) / far);
      }
      open += 1 - steepest / std.sqrt(1 + steepest * steepest);
    }
    std.textureStore(store.$, gid.xy, d.vec4f(needed, distance, open / SKY.turns, here));
  });
  const casting = root.createComputePipeline({ compute: cast });

  const shadeOf = (p: d.v2f) => {
    'use gpu';
    const uv = (p - d.vec2f(REGION.x, REGION.z)) / d.vec2f(REGION.wide, REGION.deep);
    const inside = std.all(std.ge(uv, d.vec2f())) && std.all(std.le(uv, d.vec2f(1)));
    const found = std.textureSampleLevel(shade.$, linear.$, uv, 0);
    return std.select(d.vec4f(-1, 1, 1, 0), found, inside);
  };

  /** How much sun reaches `p`, and how much sky: softer the farther the shadow falls. */
  const reaching = (p: d.v3f, normal: d.v3f) => {
    'use gpu';
    const shadow = shadeOf(p.xz + normal.xz * 0.025);
    const soft = 0.018 + shadow.y * 0.03;
    const lit = std.smoothstep(-soft, soft, p.y + 0.02 + normal.y * 0.01 - shadow.x);
    // A cliff sees more sky the higher up it is
    const foot = shadeOf(p.xz + normal.xz * 0.07);
    const high = std.saturate((p.y - foot.w) * 1.1);
    const open = std.mix(foot.z, 1, high * high * 0.8);
    const over = sun.$.cloud.xyz - p;
    const beside = over - sun.$.direction * std.dot(over, sun.$.direction);
    const shaded = std.exp(-std.dot(beside, beside) * 1.9) * sun.$.cloud.w;
    return d.vec2f(lit * (1 - shaded), open);
  };

  /** `reaching` on the chat, where long shadows have a soft edge. */
  const resting = (p: d.v2f) => {
    'use gpu';
    const up = d.vec3f(0, 1, 0);
    const reach = reaching(d.vec3f(p.x, 0, p.y), up);
    const wide = 0.012 + shadeOf(p).y * 0.014;
    let lit = reach.x;
    for (let i = 0; i < 6; i++) {
      const angle = d.f32(i) * 2.4;
      const out = std.sqrt((d.f32(i) + 0.7) / 6) * wide;
      const q = p + d.vec2f(std.cos(angle), std.sin(angle)) * out;
      lit += reaching(d.vec3f(q.x, 0, q.y), up).x;
    }
    return d.vec2f(lit / 7, reach.y);
  };

  /** Light falling on a face, to multiply its colour by; 1 where the chat is still flat. */
  const falling = (normal: d.v3f, reach: d.v2f) => {
    'use gpu';
    const facing = std.saturate(std.dot(normal, sun.$.direction));
    const above = normal.y * 0.5 + 0.5;
    const direct = sun.$.color * (facing * reach.x);
    const sky = sun.$.sky * (reach.y * (0.35 + 0.65 * above));
    const bounced = sun.$.bounce * ((1 - reach.y * 0.7) * (1.1 - 0.4 * above));
    return std.mix(d.vec3f(1), direct + sky + bounced, sun.$.desert);
  };

  return {
    sun,
    resting,
    reaching,
    falling,
    /** Casts the shadows and the sky again, after the ground or the sun moved. */
    cast(pass: TgpuComputePass) {
      casting.with(pass).dispatchWorkgroups(MAP.x / WORKGROUP, MAP.z / WORKGROUP);
    },
  };
}

export type Light = ReturnType<typeof createLight>;
