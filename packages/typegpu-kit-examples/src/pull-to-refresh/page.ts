import { cameras, passes } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { CAPACITY, type Layout } from './layout.ts';

/** What a particle shows: its normal, how open its fold is, and how far its threads stretch. */
const Look = d.struct({
  /** Where it is drawn: smoothed over its neighbours, so single links do not show. */
  world: d.vec3f,
  normal: d.vec3f,
  /** Share of the light from all round that reaches it. */
  open: d.f32,
  /** Length across and down for the printed length. */
  stretch: d.vec2f,
  /** World units per second. */
  speed: d.f32,
});

/** A point of the page as its pixels read it. */
export const Thread = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** Place on the print, in world units from the page's middle and down from the slot at rest. */
  print: d.vec2f,
  look: d.vec4f,
});

/** Particles away that a fold's sides are looked for. */
const RINGS = [2, 5, 11];

/** Draws the cloth as a grid of triangles, with normals and occlusion measured once a frame. */
export function createPage(root: TgpuRoot, cloth: Cloth, layout: Layout) {
  const { plan } = cloth;
  const looks = root.createBuffer(d.arrayOf(Look, CAPACITY)).$usage('storage');
  const measured = looks.as('mutable');
  const read = looks.as('readonly');
  const indices = root.createBuffer(d.arrayOf(d.u32, CAPACITY * 6)).$usage('index');
  let count = 0;

  const fit = ({ size }: Layout) => {
    const corners = new Uint32Array(CAPACITY * 6);
    count = 0;
    for (let row = 0; row < size.y - 1; row++) {
      for (let column = 0; column < size.x - 1; column++) {
        const a = row * size.x + column;
        const c = a + size.x;
        // Diagonals alternate, so creases run as easily one way as the other
        const quad =
          (row + column) % 2 === 0
            ? [a, c, a + 1, a + 1, c, c + 1]
            : [a, c, c + 1, a, c + 1, a + 1];
        corners.set(quad, count);
        count += 6;
      }
    }
    indices.write(corners);
  };
  fit(layout);

  const near = (column: number, row: number) => {
    'use gpu';
    const last = d.vec2i(plan.$.size) - 1;
    return cloth.at(d.u32(std.clamp(column, 0, last.x)), d.u32(std.clamp(row, 0, last.y)));
  };

  const measure = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= plan.$.size.x || gid.y >= plan.$.size.y) {
      return;
    }
    const c = d.i32(gid.x);
    const r = d.i32(gid.y);
    const at = near(c, r);
    // A wide cross of neighbours, so single links do not show in the shading
    const across = (near(c + 1, r) - near(c - 1, r)) * 2 + near(c + 2, r) - near(c - 2, r);
    const down = (near(c, r - 1) - near(c, r + 1)) * 2 + near(c, r - 2) - near(c, r + 2);
    const facing = std.cross(across, down);
    const normal = facing / std.max(std.length(facing), 1e-9);

    let shut = d.f32(0);
    for (const ring of tgpu.unroll(RINGS)) {
      for (const way of tgpu.unroll([
        d.vec2i(1, 0),
        d.vec2i(-1, 0),
        d.vec2i(0, 1),
        d.vec2i(0, -1),
        d.vec2i(1, 1),
        d.vec2i(-1, 1),
        d.vec2i(1, -1),
        d.vec2i(-1, -1),
      ])) {
        const off = near(c + way.x * ring, r + way.y * ring) - at;
        const far = std.max(std.length(off), 1e-5);
        shut += std.max(std.dot(off, normal) / far - 0.08, 0) / 24;
      }
    }
    const beside = near(c - 1, r) + near(c + 1, r) + near(c, r - 1) + near(c, r + 1);
    const corners =
      near(c - 1, r - 1) + near(c + 1, r - 1) + near(c - 1, r + 1) + near(c + 1, r + 1);
    const step = plan.$.spacing;
    measured.$[gid.y * plan.$.size.x + gid.x] = Look({
      world: at / 4 + beside / 8 + corners / 16,
      normal,
      open: std.exp(-shut * 3.4),
      stretch: d.vec2f(std.length(across), std.length(down)) / (step * 8),
      speed: std.length(at - cloth.wasAt(gid.x, gid.y)) * 480,
    });
  });
  const measuring = root.createComputePipeline({ compute: measure });

  const at = (vertex: number) => {
    'use gpu';
    const column = vertex % plan.$.size.x;
    const row = std.intdiv(vertex, plan.$.size.x);
    const look = read.$[vertex];
    const world = look.world;
    return Thread({
      position: cameras.toClip(world),
      world,
      normal: look.normal,
      print: d.vec2f(
        d.f32(column) * plan.$.spacing - plan.$.reach,
        d.f32(row) * plan.$.spacing - plan.$.rolled,
      ),
      look: d.vec4f(look.open, look.stretch, look.speed),
    });
  };

  const shape = {
    indices,
    Vertex: Thread,
    at,
    draw: (pass: { drawIndexed(count: number): void }) => pass.drawIndexed(count),
  };
  return {
    fit,
    /** Casts the page's shadow. */
    shadow: passes.drawing({ ...shape, label: 'page shadow' }),
    /** The page in the colours `pixelOf` gives. */
    drawing: (pixelOf: (thread: d.Infer<typeof Thread>) => d.v4f) =>
      passes.drawing({ ...shape, pixelOf, label: 'page' }),
    measure(pass: TgpuComputePass, { size }: Layout) {
      measuring.with(pass).dispatchWorkgroups(Math.ceil(size.x / 8), Math.ceil(size.y / 8));
    },
  };
}
