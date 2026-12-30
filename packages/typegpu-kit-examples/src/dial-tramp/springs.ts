// The coil springs between each fabric's hem and its ring

import { cameras, materials, passes, shading } from '@typegpu/kit';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { KEYS, RING } from './layout.ts';
import { PAINT } from './palette.ts';
import { hemNode, NODES, SPRING_EVERY, SPRINGS, type State } from './state.ts';

const ALONG = 44;
const AROUND = 5;
const TURNS = 5.5;
const COIL = 0.042;
const WIRE = 0.014;

const Vertex = d.struct({ position: d.vec4f, world: d.vec3f, normal: d.vec3f });

export function createSprings(root: TgpuRoot, { cloth, state }: { cloth: Cloth; state: State }) {
  const corners: number[] = [];
  for (let i = 0; i < ALONG; i++) {
    for (let k = 0; k < AROUND; k++) {
      const a = i * AROUND + k;
      const b = i * AROUND + ((k + 1) % AROUND);
      corners.push(a, a + AROUND, b, b, a + AROUND, b + AROUND);
    }
  }
  const indices = root.createBuffer(d.arrayOf(d.u32, corners.length), corners).$usage('index');
  const hems = tgpu.const(
    d.arrayOf(d.u32, SPRINGS),
    Array.from({ length: SPRINGS }, (_, k) => hemNode(k * SPRING_EVERY)),
  );
  const skin = cloth.skin.buffer.as('readonly');

  return passes.drawing({
    label: 'springs',
    Vertex,
    indices,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const key = std.intdiv(instanceIndex, SPRINGS);
      const own = hems.$[instanceIndex % SPRINGS];
      const at = state.places.$[key].at;
      const disc = state.flat.$[own].at;
      const thick = std.sqrt(at.w);
      const from = at.xyz + d.vec3f(disc.x, 0, disc.y) * (RING.middle * at.w);
      const to = skin.$[key * NODES + own].position;
      const way = to - from;
      const ahead = std.normalize(way);
      const side = std.normalize(std.cross(ahead, d.vec3f(0, 1, 0)));
      const up = std.cross(side, ahead);

      const t = d.f32(std.intdiv(vertexIndex, AROUND)) / ALONG;
      const turn = t * TURNS * 2 * Math.PI;
      const out = side * std.cos(turn) + up * std.sin(turn);
      const round = (d.f32(vertexIndex % AROUND) / AROUND) * 2 * Math.PI;
      // The coil closes to a hook at both ends
      const wide = COIL * thick * std.smoothstep(0, 0.12, t) * std.smoothstep(1, 0.88, t);
      const normal = out * std.cos(round) + ahead * std.sin(round);
      const world = from + way * t + out * wide + normal * (WIRE * thick);
      return Vertex({ position: cameras.toClip(world), world, normal });
    },
    pixelOf: (vertex) => {
      'use gpu';
      const steel = materials.metal(PAINT.steel, 0.28);
      const point = shading.pointAt(vertex.world, vertex.normal);
      // Sparks this small would only show as the lens's pattern of samples
      return d.vec4f(std.min(shading.shade(steel, point), d.vec3f(1.6)), 1);
    },
    draw(pass) {
      pass.drawIndexed(corners.length, SPRINGS * KEYS);
    },
  });
}
