import { srgbToLinear } from '@typegpu/color';
import { cameras, passes } from '@typegpu/kit';
import { mulberry32 } from 'math/random';
import { d, std, type TgpuRenderCommands, type TgpuRoot } from 'typegpu';
import type { Fleet } from './canopy.ts';
import { BIN, heightAt } from './ground.ts';
import { BOUNCE, hazed, SKYLIGHT, SUN, SUNLIGHT } from './light.ts';
import { FILTER } from './shade.ts';

const AROUND = 12;
const DOWN = 8;
const COUNT = 900;
/** Room kept clear round the landing target. */
const CLEAR = 50;
/** Nothing stands nearer the viewer than this, where it would block the picture. */
const NEAREST = -8;

const Tree = d.struct({ at: d.vec3f, wide: d.f32, tint: d.vec3f, tall: d.f32 });
const Leaf = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  tint: d.vec3f,
  up: d.f32,
});

const GREENS = [
  [0.16, 0.27, 0.11],
  [0.22, 0.32, 0.12],
  [0.12, 0.22, 0.13],
  [0.42, 0.34, 0.12],
  [0.46, 0.22, 0.1],
].map(([r, g, b]) => srgbToLinear(d.vec3f(r!, g!, b!)));

/** Oaks and poplars in clumps and rows over the fields, which throw the evening's long shadows. */
export function createTrees(root: TgpuRoot, { air }: Fleet) {
  const random = mulberry32.create(21);
  const next = () => mulberry32.sample(random);
  const trees: d.InferInput<typeof Tree>[] = [];
  while (trees.length < COUNT) {
    // A clump or a row, denser near, spread over the view
    const reach = 30 + 420 * next() ** 1.8;
    const angle = (next() * 2 - 1) * 1.25;
    const x = Math.sin(angle) * reach;
    const z = 20 - Math.cos(angle) * reach;
    const row = next() < 0.45;
    const lean = next() * Math.PI;
    const many = 3 + Math.floor(next() * 9);
    const poplars = next() < 0.4;
    for (let k = 0; k < many && trees.length < COUNT; k++) {
      const along = row ? (k - many / 2) * (poplars ? 3.1 : 5.4) : 0;
      const loose = row ? 0.7 : 5.5;
      const at = [
        x + Math.cos(lean) * along + (next() - 0.5) * 2 * loose,
        z + Math.sin(lean) * along + (next() - 0.5) * 2 * loose,
      ] as const;
      if (Math.hypot(at[0] - BIN.x, at[1] - BIN.z) < CLEAR || at[1] > NEAREST) continue;
      const wide = poplars ? 1 + next() * 0.4 : 2 + next() * 1.5;
      trees.push({
        at: [at[0], heightAt(at[0], at[1]), at[1]],
        wide,
        tall: poplars ? 5.5 + next() * 3 : wide * (0.85 + next() * 0.3),
        tint: GREENS[next() < 0.16 ? 3 + Math.floor(next() * 2) : Math.floor(next() * 3)]!,
      });
    }
  }
  const rows = root.createReadonly(d.arrayOf(Tree, trees.length), trees);

  const corners: number[] = [];
  for (let low = 0; low < DOWN; low++) {
    for (let turn = 0; turn < AROUND; turn++) {
      const a = low * (AROUND + 1) + turn;
      const b = a + AROUND + 1;
      corners.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  const indices = root.createBuffer(d.arrayOf(d.u32, corners.length), corners).$usage('index');

  const parts = {
    Vertex: Leaf,
    indices,
    draw: (pass: TgpuRenderCommands) => pass.drawIndexed(corners.length, COUNT),
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const tree = Tree(rows.$[instanceIndex]);
      const turn = (d.f32(vertexIndex % (AROUND + 1)) / AROUND) * Math.PI * 2;
      const fall = (d.f32(std.intdiv(vertexIndex, d.u32(AROUND + 1))) / DOWN) * Math.PI;
      const ball = d.vec3f(
        std.cos(turn) * std.sin(fall),
        std.cos(fall),
        std.sin(turn) * std.sin(fall),
      );
      // Lumps of leaves
      const seed = d.f32(instanceIndex) * 1.7;
      const lump =
        1 +
        0.13 * std.sin(ball.x * 5 + seed) * std.sin(ball.y * 4.3 + seed * 1.3) +
        0.1 * std.sin(ball.z * 7.3 + seed * 0.7) * std.cos(ball.y * 6.1 + ball.x * 4);
      const size = d.vec3f(tree.wide, tree.tall, tree.wide);
      const world = tree.at + d.vec3f(0, tree.tall * 0.88, 0) + ball * size * lump;
      const high = (ball.y + 1) * tree.tall * 0.5;
      const sway = std.sin(air.$.time * 1.4 + tree.at.x * 0.13 + tree.at.z * 0.09) - 0.6;
      world.x += sway * high * high * 0.004 * std.min(std.length(air.$.wind) * 2, 4);
      return Leaf({
        position: cameras.toClip(world),
        world,
        normal: std.normalize(ball / size),
        tint: tree.tint,
        up: ball.y * 0.5 + 0.5,
      });
    },
  };

  return {
    drawing: passes.drawing({
      ...parts,
      label: 'trees',
      pixelOf: ({ world, normal, tint, up }) => {
        'use gpu';
        const eye = cameras.current.$.position;
        const rough = d.vec3f(
          std.sin(world.x * 5.1 + world.y * 3),
          std.sin(world.y * 4.7 + world.z * 3.3),
          std.sin(world.z * 5.3 + world.x * 2.7),
        );
        const n = std.normalize(normal + rough * 0.3);
        const lit = std.saturate(std.dot(n, SUN) * 0.85 + 0.15);
        const toward = std.normalize(world - eye);
        // Leaves on the rim let a low sun behind them through
        const rim = std.pow(1 - std.abs(std.dot(std.normalize(normal), toward)), 2.5);
        const through = rim * std.pow(std.saturate(std.dot(toward, SUN)), 3) * 0.9;
        const sky = std.mix(BOUNCE * 0.6, SKYLIGHT, n.y * 0.5 + 0.5) * (0.35 + 0.65 * up);
        const color = tint * (SUNLIGHT * (lit * 0.95 + through) + sky);
        return d.vec4f(hazed(color, world, eye), 1);
      },
    }),
    shadow: passes.drawing({
      ...parts,
      label: 'shadows of trees',
      blend: FILTER,
      pixelOf: () => {
        'use gpu';
        return d.vec4f(0.3, 0.3, 0.3, 1);
      },
    }),
  };
}
