// The river as seen: refraction to the bed, absorption, reflected cliffs, foam that rides the flow

import { cameras, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { pixelAt, vertexAt, type Block, type Grid } from './block.ts';
import { bubble, CELLS, uvOf } from './layout.ts';
import type { Light } from './light.ts';
import type { Rock } from './rock.ts';
import type { Water } from './water.ts';

/** Light a unit of water takes from red, green and blue, and the colour it scatters back. */
const ABSORB = d.vec3f(9.5, 1.7, 1.9);
const TEAL = d.vec3f(0.015, 0.42, 0.4);
const MUD = d.vec3f(0.42, 0.17, 0.07);
const FOAM = d.vec3f(0.98, 0.97, 0.93);
/** Depths, in units, below which there is no water to see, and at which it is all there. */
const SHORE = 0.007;
const MIRROR = { steps: 14, far: 2.4 };
/** Seconds a patch of ripples is carried before it starts again. */
const CARRY = 0.7;

export function createRiver(
  root: TgpuRoot,
  options: { rock: Rock; light: Light; water: Water; block: Block; grid: Grid },
) {
  const { rock, light, water, block, grid } = options;
  const river = water.river.createView(d.texture2d(d.f32));
  const face = water.face.createView(d.texture2d(d.f32));
  const linear = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const Vertex = d.struct({ position: d.vec4f, world: d.vec3f });

  /** Slopes of ripples carried by the flow, in two layers that take turns starting again. */
  const ripplesAt = (p: d.v2f, velocity: d.v2f, scale: number) => {
    'use gpu';
    const t = block.look.$.time / CARRY;
    const one = std.fract(t);
    const two = std.fract(t + 0.5);
    const a = rock.noise((p - velocity * (one * CARRY)) * scale);
    const b = rock.noise((p - velocity * (two * CARRY)) * scale + 0.37);
    return std.mix(a, b, std.abs(one * 2 - 1));
  };

  const skyAt = (way: d.v3f) => {
    'use gpu';
    const high = std.saturate(way.y);
    const horizon = light.sun.$.color * 0.24;
    return std.mix(horizon, light.sun.$.sky * 1.25, std.pow(high, 0.55));
  };

  const surface = passes.drawing({
    label: 'river',
    indices: grid.buffer,
    draw: (pass) => pass.drawIndexed(grid.count),
    Vertex,
    at: (index) => {
      'use gpu';
      const p = vertexAt(index);
      const cell = d.vec2u(index % CELLS.x, std.intdiv(index, CELLS.x));
      const held = std.textureLoad(river.$, cell, 0).x;
      const level = std.textureLoad(face.$, cell, 0).x;
      const world = d.vec3f(
        p.x,
        level + std.select(d.f32(-0.01), d.f32(0.0015), held > 0.0004),
        p.y,
      );
      return Vertex({ position: cameras.toClip(world), world });
    },
    cutout: ({ world }) => {
      'use gpu';
      const held = std.textureSampleLevel(river.$, linear.$, uvOf(world.xz), 0).x;
      const slope = std.textureSampleLevel(face.$, linear.$, uvOf(world.xz), 0).yz;
      // Rain that runs down a cliff wets it without a sheet of water to see
      const least = SHORE + std.smoothstep(0.6, 0.95, std.length(slope)) * 0.007;
      return held < least || bubble(world.xz) > 0;
    },
    pixelOf: ({ world }) => {
      'use gpu';
      const uv = uvOf(world.xz);
      const flow = std.textureSampleLevel(river.$, linear.$, uv, 0);
      const level = std.textureSampleLevel(face.$, linear.$, uv, 0);
      const pixel = pixelAt(world);
      const speed = std.length(flow.yz);
      const v = std.normalize(cameras.current.$.position - world);

      const smooth = d.vec3f(
        level.y,
        std.sqrt(std.max(1 - level.y * level.y - level.z * level.z, 0.0025)),
        level.z,
      );
      const ripple = ripplesAt(world.xz, flow.yz, 0.42);
      const small = ripplesAt(world.xz + 3, flow.yz, 0.9);
      const deep = std.smoothstep(0.02, 0.1, flow.x);
      const rough = (0.035 + std.min(speed, 2.5) * 0.11) * deep * std.saturate(0.03 / pixel);
      const chop = d.vec3f(ripple.y + small.x * 0.5, 0, ripple.w + small.y * 0.5) * rough;
      // The reply's rings: the grid carries its wave, and this the finer ones round it
      const landed = world.xz - block.look.$.ring.xy;
      const age = block.look.$.ring.z;
      const away = std.max(std.length(landed), 0.001);
      const front =
        std.smoothstep(0.02, -0.03, away - age * 0.62) * std.exp(-age * 1.5 - away * 1.2);
      const rings = std.sin((away - age * 0.62) * 62) * front * std.step(age, 4);
      const normal = std.normalize(
        smooth + chop + d.vec3f(landed.x / away, 0, landed.y / away) * (rings * 0.5),
      );
      const steep = 1 - std.smoothstep(0.45, 0.85, smooth.y);

      // Down to the bed, bent by the surface, and dimmed by the way there and back
      const bent = std.refract(v * -1, normal, 1 / 1.33);
      let way = flow.x / std.max(-bent.y, 0.3);
      for (let i = 0; i < 2; i++) {
        const under = block.landAt(world.xz + bent.xz * way).x;
        way = std.clamp((world.y - under) / std.max(-bent.y, 0.3), 0, std.min(flow.x * 3, 0.7));
      }
      const bed = world + bent * way;
      const found = block.landAt(bed.xz);
      const floor = d.vec3f(
        found.y,
        std.sqrt(std.max(1 - found.y * found.y - found.z * found.z, 0.01)),
        found.z,
      );
      const stone = rock.topAt(bed, floor, 0.55, d.f32(0), pixel);
      const reach = light.reaching(world, smooth);
      // Ripples gather the sun into a net on the bed
      const net = ripplesAt(bed.xz + 1.7, flow.yz * 0.8, 0.4);
      const caustic = std.pow(1 - std.saturate(std.abs(net.y + net.x * 0.4) * 1.6), 5);
      const depth = std.smoothstep(0.02, 0.07, flow.x);
      const dappled = light.falling(stone.normal, reach) * (0.85 + caustic * 1.5 * depth * reach.x);
      // A film only darkens the rock and glints
      const full = std.smoothstep(0.008, 0.04, flow.x);
      const kept = std.exp(ABSORB * -(way * 1.35 * full));
      const white = light.falling(d.vec3f(0, 1, 0), reach);
      const silt = std.smoothstep(0.5, 2.4, speed) * 0.42;
      const body = std.mix(TEAL, MUD, silt) * white;
      let color =
        stone.color * dappled * kept +
        body * ((1 - std.exp(-way * (1.2 + way * 34))) * full * 0.75);

      // The cliffs and the sky in the mirror
      const back = std.reflect(v * -1, normal);
      const up = std.normalize(d.vec3f(back.x, std.max(back.y, 0.05), back.z));
      let mirrored = skyAt(up);
      for (let i = 1; i <= MIRROR.steps; i++) {
        const t = d.f32(i) / MIRROR.steps;
        const q = world + up * (MIRROR.far * t * t + 0.02);
        const h = block.landAt(q.xz).x;
        if (h > q.y && bubble(q.xz) < 0) {
          const wall = light.reaching(q, d.vec3f(0, 0, 1));
          mirrored = rock.bedsAt(q, pixel * 2) * light.falling(d.vec3f(-0.2, 0.1, 0.97), wall);
          break;
        }
      }
      const facing = std.saturate(std.dot(normal, v));
      const fresnel = 0.035 + 0.965 * std.pow(1 - facing, 4.2);
      color = std.mix(color, mirrored, fresnel * (1 - steep * 0.6));

      // Foam, torn into lace as it thins, combed downwards on the falls
      const lace = ripplesAt(world.xz + 5, flow.yz, 0.62);
      const comb = rock.noise(
        d.vec2f((world.x * 0.5 + world.z) * 1.7, world.y * 0.25 + block.look.$.time * 0.75),
      );
      const torn = std.mix(lace.y * 0.5 + lace.x * 0.3, comb.y * 0.75, steep) + 0.5;
      const amount = std.saturate(
        flow.w * 0.86 +
          steep * std.smoothstep(0.01, 0.03, flow.x) * std.smoothstep(0.5, 1.4, speed) * 0.8,
      );
      // A fall is never all white: its streaks show the water between them
      const most = std.min(amount, std.mix(1, 0.7, steep));
      const foam = std.smoothstep(1 - most, 1.42 - most, torn) * std.smoothstep(0, 0.012, flow.x);
      const froth = FOAM * white * std.mix(0.62, 1.12, std.smoothstep(0.2, 0.95, torn));
      color = std.mix(color, froth, foam);

      // Glints, and a bright line where the water meets the shore
      const h = std.normalize(v + light.sun.$.direction);
      const facet = std.saturate(std.dot(normal, h));
      const glint =
        std.pow(facet, 420) * 9 + std.pow(facet, 60) * 0.35 * std.smoothstep(0.01, 0.05, flow.x);
      const shore = 1 - std.smoothstep(SHORE, SHORE + 0.006, flow.x);
      color += light.sun.$.color * (glint * reach.x * (1 - foam));
      color += white * (shore * 0.12 + std.max(rings, 0) * 0.55);
      return d.vec4f(color, 1);
    },
  });

  return { surface };
}
