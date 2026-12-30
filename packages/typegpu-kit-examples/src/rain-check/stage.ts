import { instances, materials, shading, type Instances, type MeshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, std, type TgpuRoot } from 'typegpu';
import { groundAt, hollowAt, linesAt } from './ground.ts';
import { poseOf } from './bodies.ts';
import type { Meetings } from './meetings.ts';
import { BOARD, type Print } from './print.ts';
import type { Water } from './water.ts';
import { COUNT, GRID, INKS, LIP, MEETINGS, PAGE, slotOf, SPOUT } from './week.ts';

const PAPER = d.vec3f(0.86, 0.85, 0.83);
const SHELL = d.vec3f(0.9, 0.89, 0.88);
const INK = d.vec3f(0.13, 0.15, 0.22);
const LINE = d.vec3f(0.42, 0.47, 0.58);
/** The page's thickness, and the rim's height and width. */
const SLAB = { under: -0.46 };
const RIM = { top: 0.8, wide: 0.24, round: 0.11 };
/** Vertices of the page along each side: 20 a day column. */
const NET = 20;
const HALF = d.vec2f(PAGE.width / 2, PAGE.depth / 2);

/** The box every rounded solid is stretched from. */
const ROUND = 0.1;
const cushion = meshes.roundedBox({ radius: ROUND, segments: 6 });

/** Stretches the unit box to `half` with corners of `round`, its top swollen by `puff`. */
const stretched = (
  vertex: d.InferGPU<typeof meshes.Vertex>,
  half: d.v3f,
  round: number,
  puff: number,
) => {
  'use gpu';
  const flat = 0.5 - ROUND;
  const p = vertex.position;
  const inner = std.clamp(p / flat, d.vec3f(-1), d.vec3f(1));
  const past = (p - std.clamp(p, d.vec3f(-flat), d.vec3f(flat))) * (round / ROUND);
  const shaped = meshes.Vertex(vertex);
  shaped.position = inner * (half - round) + past;
  const crown = (1 - inner.x * inner.x) * (1 - inner.z * inner.z) * std.saturate(inner.y);
  shaped.position.y += puff * crown;
  const tilt = d.vec3f(inner.x / half.x, 0, inner.z / half.z) * (2 * puff * std.saturate(inner.y));
  shaped.normal = std.normalize(vertex.normal + tilt * vertex.normal.y);
  shaped.uv = shaped.position.xz;
  return shaped;
};

const Shell = instances.define('Shell', {
  host: { half: d.vec3f, round: d.f32 },
  deform: (vertex, it) => {
    'use gpu';
    return stretched(vertex, it.half, it.round, d.f32(0));
  },
});

const PITCH = -0.62;

/** The tray the week lies in: page, rim and the board at its head. */
export function createTray(root: TgpuRoot, pool: MeshPool, water: Water, print: Print) {
  const Page = instances.define('Page', {
    deform: (vertex) => {
      'use gpu';
      const sheet = meshes.Vertex(vertex);
      // The rows past the front edge hang down it
      const spread = vertex.position.xz + d.vec2f(0, 1 / NET);
      const at = std.min(spread, HALF);
      const under = std.step(HALF.y + 0.001, spread.y);
      const y = std.mix(groundAt(at, water.weather.$.open), SLAB.under, under);
      sheet.position = d.vec3f(at.x, y, at.y);
      return sheet;
    },
    material: (pixel, base) => {
      'use gpu';
      const made = shading.Material(base);
      const at = pixel.point.position.xz;
      if (at.y > LIP.from - 0.03) {
        // The spout is enamelled, so that what jams it shows
        const beside = std.abs(at.x - SPOUT.x) - SPOUT.half;
        made.color = std.mix(INKS.peacock, SHELL, std.smoothstep(0.05, 0.07, beside));
        made.roughness = 0.35;
        return made;
      }
      const uv = at / (HALF * 2) + 0.5;
      const ink = std.textureSampleLevel(print.sheet.$, print.smooth.$, uv, 0).x;
      const lines = linesAt(at);
      const weekend = std.step(GRID.left + 5, at.x) * std.step(at.x, GRID.left + 7);
      let color = PAPER * std.mix(1, 0.93, std.max(weekend, hollowAt(at) * 0.6));
      color = std.mix(color, LINE, std.max(lines.x * 0.75, lines.y * 0.4));
      color = std.mix(color, INK, ink * 0.85);

      const here = water.surfaceAt(at);
      const trace = water.traceAt(at);
      const wet = trace.y;
      // Damp paper is darker and a little blue, and shines
      color *= std.mix(d.vec3f(1), d.vec3f(0.7, 0.76, 0.84), wet);
      const deep = std.smoothstep(0.004, 0.06, here.y);
      color *= std.mix(1, trace.z, deep);
      made.color = d.vec3f(color);
      made.roughness = std.mix(0.8, 0.28, wet);
      return made;
    },
  });
  /** Lights the page by its engraved relief, worked out at each pixel. */
  const lit = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const carved = shading.Point(point);
    const at = point.position.xz;
    const open = water.weather.$.open;
    if (at.y > HALF.y - 0.002) {
      carved.normal = d.vec3f(0, 0, 1);
    } else {
      const e = 0.006;
      const slope = d.vec2f(
        groundAt(at + d.vec2f(e, 0), open) - groundAt(at - d.vec2f(e, 0), open),
        groundAt(at + d.vec2f(0, e), open) - groundAt(at - d.vec2f(0, e), open),
      );
      carved.normal = std.normalize(d.vec3f(-slope.x, 2 * e, -slope.y));
    }
    return shading.shade(material, carved);
  };
  const page = pool.add(
    meshes.plane({
      width: PAGE.width,
      depth: PAGE.depth + 2 / NET,
      widthSegments: PAGE.width * NET,
      depthSegments: PAGE.depth * NET + 2,
    }),
  );
  const box = pool.add(cushion);
  const pages = instances.create(root, pool, { kind: Page, capacity: 1 });
  pages.add(page);

  const shells = instances.create(root, pool, { kind: Shell, capacity: 8 });
  const shell = (low: readonly number[], high: readonly number[], round: number = RIM.round) =>
    shells.add(box, {
      position: low.map((l, a) => (l + high[a]!) / 2) as [number, number, number],
      half: low.map((l, a) => (high[a]! - l) / 2) as [number, number, number],
      round,
      ...materials.glossy(SHELL, 0.35),
    });
  const { under } = SLAB;
  const [x, z] = [PAGE.width / 2, PAGE.depth / 2];
  shell([-x - RIM.wide, under, -z - RIM.wide], [-x, RIM.top, z + 0.03]);
  shell([x, under, -z - RIM.wide], [x + RIM.wide, RIM.top, z + 0.03]);
  shell([-x - RIM.wide, under, -z - RIM.wide], [x + RIM.wide, RIM.top, -z]);
  shell([-x - 0.02, under - 0.02, -z], [x + 0.02, under + 0.1, z + 0.01], 0.04);

  const Board = instances.define('Board', {
    host: { half: d.vec3f },
    deform: (vertex, it) => {
      'use gpu';
      const shaped = stretched(vertex, it.half, 0.12, d.f32(0));
      shaped.uv = shaped.position.xy;
      return shaped;
    },
    material: (pixel, base) => {
      'use gpu';
      const made = shading.Material(base);
      const uv = pixel.point.uv / d.vec2f(BOARD.width, -BOARD.height) + 0.5;
      const ink = std.textureSample(print.banner.$, print.smooth.$, uv).xyz;
      const facing = std.dot(pixel.point.normal, d.vec3f(0, std.sin(-PITCH), std.cos(PITCH)));
      made.color = std.mix(SHELL, ink, std.step(0.97, facing));
      // It leans away from the sun, so the paper glows a little of its own
      made.emission = made.color * (0.3 * std.step(0.97, facing));
      return made;
    },
  });
  const boards = instances.create(root, pool, { kind: Board, capacity: 1 });
  boards.add(box, {
    position: [0, RIM.top + 0.42, -z - 0.52],
    rotation: [Math.sin(PITCH / 2), 0, 0, Math.cos(PITCH / 2)],
    half: [BOARD.width / 2, BOARD.height / 2, 0.13],
    ...materials.glossy(SHELL, 0.45),
  });

  return {
    drawings: [
      pages.renderer().pipe((cfg) => cfg.with(instances.shade, lit)),
      shells.renderer(),
      boards.renderer(),
    ],
    box,
  };
}

/** The meetings as soft blocks, printed with their titles. */
export function createBlocks(
  root: TgpuRoot,
  {
    pool,
    box,
    meetings,
    water,
    print,
  }: {
    readonly pool: MeshPool;
    readonly box: ReturnType<typeof createTray>['box'];
    readonly meetings: Meetings;
    readonly water: Water;
    readonly print: Print;
  },
) {
  const Block = instances.define('Block', {
    host: { meeting: d.u32, home: d.vec2f, size: d.vec3f },
    place: (it) => {
      'use gpu';
      const body = meetings.bodyOf(it.meeting);
      const s = body.squash;
      const shown = std.select(d.f32(0), body.scale, body.life < 2);
      const rotation = poseOf(body.yaw, body.lean);
      const scale = d.vec3f(1 - s * 0.45, 1 + s, 1 - s * 0.45) * shown;
      const middle = instances.rotate(rotation, d.vec3f(0, it.size.y * scale.y, 0));
      // It leans about the middle of its waterline, not a corner
      return instances.Placement({
        rotation,
        position: body.at + middle,
        scale,
      });
    },
    deform: (vertex, it) => {
      'use gpu';
      return stretched(vertex, it.size, 0.095, 0.028);
    },
    material: (pixel, base) => {
      'use gpu';
      const it = pixel.instance;
      const made = shading.Material(base);
      const up = instances.rotate(it.rotation, d.vec3f(0, 1, 0));
      const local = pixel.point.uv;
      const uv = (it.home + local) / d.vec2f(PAGE.width, PAGE.depth) + 0.5;
      const ink = std.textureSample(print.sheet.$, print.smooth.$, uv).y;
      const top = std.smoothstep(0.75, 0.9, std.dot(up, pixel.point.normal));
      // The darker bar down its left, as calendars draw it
      const bar = std.smoothstep(0.052, 0.046, local.x + it.size.x) * top;
      const at = pixel.point.position;
      const level = water.surfaceAt(at.xz).x;
      const now = water.weather.$;
      const under = std.smoothstep(1.4, 1, std.length(at.xz - now.at) / now.radius);
      const soaked = std.saturate(now.rain * 2 * under + std.smoothstep(0.1, 0, at.y - level));
      let color = base.color * std.mix(1, 0.78, std.max(bar, soaked * 0.45));
      color = std.mix(color, d.vec3f(1, 0.99, 0.97), ink * top);
      made.color = d.vec3f(color);
      made.roughness = std.mix(0.62, 0.22, soaked);
      return made;
    },
  });
  const blocks: Instances<typeof Block> = instances.create(root, pool, {
    kind: Block,
    capacity: COUNT,
  });
  MEETINGS.forEach((meeting, i) => {
    const { x, z, halfX, halfZ } = slotOf(meeting);
    blocks.add(box, {
      meeting: i,
      home: [x, z],
      size: [halfX, meeting.height / 2, halfZ],
      color: INKS[meeting.ink],
    });
  });
  return blocks.renderer();
}
