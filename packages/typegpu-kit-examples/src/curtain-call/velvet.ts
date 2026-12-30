import { cameras, passes } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { BEND, threadAt } from './rig.ts';
import { COLS, HALVES, HEM, ROWS } from './layout.ts';
import { TO_LAMP, TURN, type Light } from './light.ts';

/** Rows of the gold braid sewn above the fringe. */
const BRAID = 6;
/** Strands of fringe to a thread's width, and the segments each bends in. */
const STRANDS = 2;
const BENDS = ROWS - 1 - HEM;

/** Colours of a thread at rest and of ones pulled ever harder, in linear values. */
const STRAIN = tgpu.const(d.arrayOf(d.vec3f, 5), [
  d.vec3f(0.035, 0.05, 0.3),
  d.vec3f(0.02, 0.42, 0.62),
  d.vec3f(0.95, 0.55, 0.05),
  d.vec3f(1, 0.2, 0.06),
  d.vec3f(1.5, 1.2, 0.85),
]);
/** The strain that is drawn hottest, and the fold batches lit up in a second. */
const HOTTEST = 0.16;
/** Strain of the velvet's own weight, which is not drawn. */
const SLACK = 0.02;
const SWEEP = 5;

/** A point of the velvet. */
const Point = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  /** Column and row, in threads. */
  thread: d.vec2f,
  nap: d.vec2f,
  open: d.f32,
  strain: d.f32,
});

/** A point of a strand of the fringe. */
const Bullion = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  right: d.vec3f,
  /** From -1 to 1 across the strand, and from 0 to 1 down it. */
  at: d.vec2f,
  open: d.f32,
  seed: d.f32,
});

/** Braid woven of gold cord between two piped edges, at `row` threads above the fringe. */
const braid = (thread: d.v2f, up: number) => {
  'use gpu';
  const v = up / BRAID;
  const edge = std.smoothstep(0.32, 0.42, std.abs(v - 0.5));
  const wave = std.sin(thread.x * 0.9) * 0.22;
  const one = std.abs(v - 0.5 - wave);
  const two = std.abs(v - 0.5 + wave);
  return d.vec2f(std.max(edge, 1 - std.smoothstep(0.05, 0.13, std.min(one, two))), edge);
};

/** The velvet's two halves, its gold braid and its fringe, drawn from the cloth's threads. */
export function createVelvet(root: TgpuRoot, cloth: Cloth, light: Light) {
  const now = cloth.now.buffer.as('readonly');
  const threads = cloth.threads.buffer.as('readonly');
  const { mood } = light;

  const quads = (COLS - 1) * HEM * HALVES;
  const corners = new Uint32Array(quads * 6);
  let next = 0;
  for (let half = 0; half < HALVES; half++) {
    for (let r = 0; r < HEM; r++) {
      for (let c = 0; c < COLS - 1; c++) {
        const i = (half * ROWS + r) * COLS + c;
        corners.set([i, i + COLS, i + 1, i + 1, i + COLS, i + COLS + 1], next);
        next += 6;
      }
    }
  }
  const indices = root.createBuffer(d.arrayOf(d.u32, quads * 6)).$usage('index');
  indices.write(corners);

  /** Light from the footlights on a point facing `normal`, as a colour per unit of their level. */
  const fromBelow = (point: d.v3f, normal: d.v3f, wrap: number) => {
    'use gpu';
    const down = d.vec3f(0, -mood.$.window.y - 0.02 - point.y, 0.02 - point.z);
    const far = std.length(down);
    const facing = std.saturate((std.dot(normal, down / far) + wrap) / (1 + wrap));
    return light.footColor * (facing / (0.16 + far * far * 2.4));
  };

  /** Light that spills from the stage through the gap. */
  const fromStage = (point: d.v3f, normal: d.v3f) => {
    'use gpu';
    const to = d.vec3f(0, -0.15, -0.75) - point;
    const far = std.length(to);
    return light.stageColor * (std.saturate(std.dot(normal, to / far) + 0.12) / (0.3 + far * far));
  };

  /**
   * Velvet: a pile of upright fibres, dark where you look down into it and bright where you look
   * across its tips. The normal bends with the way the pile lies.
   */
  const pile = (
    point: d.v3f,
    face: d.v3f,
    thread: d.v2f,
    nap: d.v2f,
    open: number,
    strain: number,
  ) => {
    'use gpu';
    const view = std.normalize(cameras.current.$.position - point);
    const crush = perlin2d.sample(thread * d.vec2f(0.06, 0.034) + 3.7);
    const warp = d.vec2f(crush, perlin2d.sample(thread * d.vec2f(0.05, 0.09) + 31.1)) * 5;
    const crease = perlin2d.sample((thread + warp) * d.vec2f(0.21, 0.075) + 11.3);
    const fuzz = perlin2d.sample(thread * 2.3) * 0.6 + perlin2d.sample(thread * 5.1) * 0.4;
    const lie =
      nap * 0.75 +
      d.vec2f(crease * 0.42 + fuzz * 0.2, -0.12 + crush * 0.5 + crease * 0.3 + fuzz * 0.16);
    const normal = std.normalize(face + d.vec3f(lie, 0));

    const toEye = std.saturate(std.dot(normal, view));
    const rim = 1 - toEye;
    const tips = std.pow(rim, 2.2);
    const lamp = light.lamp();
    const past = light.pastVelvet(point, face, 2.6, TURN) * light.throughWindow(point);
    const toLamp = std.dot(normal, TO_LAMP);
    const lit = std.saturate((toLamp + 0.18) / 1.18) * past;
    // Fibres catch light that runs across them: the sheen of an inverted lobe about the half vector
    const middle = std.normalize(TO_LAMP + view);
    const skew = std.saturate(1 - std.dot(normal, middle) ** 2);
    // Crushed pile lies in patches, some of which turn their tips to the light
    const patches = std.saturate(0.62 + crease * 0.85 + crush * 0.55);
    const lobe = std.pow(skew, 1.35) * patches;

    const dye = mood.$.dye;
    const bright = std.mix(dye, d.vec3f(1, 0.4, 0.4), 0.13) * mood.$.sheen;
    const deep = open * open;
    let color = dye * lamp * (lit * 0.12);
    color += bright * lamp * (lit * lobe * 1.5 + past * tips * 0.8);

    const foot = fromBelow(point, normal, 0.25) * (mood.$.foot * std.mix(0.35, 1, open));
    color += foot * (dye * 0.34 + bright * (tips * 0.7 + 0.1));
    const stage = fromStage(point, normal) * (mood.$.stage * open);
    color += stage * (dye * 0.5 + bright * tips * 0.4);

    // The room's own light, which folds shut out, and what the folds hand each other: more red
    const room = std.mix(d.vec3f(0.07, 0.05, 0.09), d.vec3f(0.42, 0.4, 0.42), mood.$.house);
    color += room * (dye * deep * 0.55 + bright * (tips * deep * 0.5));
    color += dye * dye * ((1 - deep) * open * 0.1 * (mood.$.house + 0.2));
    color *= std.mix(0.42, 1, open) * (1 + fuzz * 0.3);
    if (mood.$.nerds > 0.01) {
      // It comes and goes from the hooks down
      const seen = std.saturate(mood.$.nerds * 2.2 - 1.2 + (thread.y % ROWS) / HEM);
      // How hard each thread is pulled, over the blocks of threads whose folds are solved together
      const block = std.floor(thread / BEND);
      const which = (block.x % 2) + (block.y % 2) * 2;
      const cell = std.fract(thread / BEND) - 0.5;
      const seam = std.smoothstep(0.5, 0.34, std.max(std.abs(cell.x), std.abs(cell.y)));
      const turn = std.floor(mood.$.time * SWEEP) % 4;
      const lights = std.select(d.f32(0.55), d.f32(1.5), which === turn);
      const heat = std.saturate((strain - SLACK) / HOTTEST) * 4;
      const low = d.u32(std.min(std.floor(heat), 3));
      const hue = std.mix(STRAIN.$[low], STRAIN.$[low + 1], heat - d.f32(low));
      const plain = 0.12 + (lit * 0.7 + tips * 0.5 * past + room.x * 0.5) * open;
      color = std.mix(
        color,
        hue * (plain * lights * std.mix(0.3, 1.2, seam)),
        std.max(seen, std.smoothstep(0.97, 1, mood.$.nerds)),
      );
    }
    return color;
  };

  /** Gold thread: a warm metal under the lamp, the footlights and the room. */
  const gold = (point: d.v3f, normal: d.v3f, along: d.v3f, open: number) => {
    'use gpu';
    const view = std.normalize(cameras.current.$.position - point);
    const past = light.pastVelvet(point, normal, 2, TURN) * light.throughWindow(point);
    const lamp = light.lamp() * past;
    const middle = std.normalize(TO_LAMP + view);
    const slant = std.dot(along, middle);
    const glint =
      std.pow(std.saturate(1 - slant * slant), 26) * std.saturate(std.dot(normal, middle));
    const metal = d.vec3f(0.95, 0.5, 0.11);
    let color = metal * lamp * (std.saturate(std.dot(normal, TO_LAMP)) * 0.55);
    color += d.vec3f(1, 0.74, 0.34) * lamp * (glint * 0.9);
    color += metal * fromBelow(point, normal, 0.4) * (mood.$.foot * 0.55);
    const room = std.mix(d.vec3f(0.05, 0.04, 0.06), d.vec3f(0.3, 0.27, 0.24), mood.$.house);
    color += metal * room * (0.4 + 0.6 * std.saturate(normal.y * 0.5 + 0.5));
    return color * std.mix(0.25, 1, open);
  };

  const velvet = passes.drawing({
    label: 'velvet',
    indices,
    draw: (pass) => pass.drawIndexed(quads * 6),
    Vertex: Point,
    at: (i) => {
      'use gpu';
      const world = now.$[i].xyz;
      const thread = threads.$[i];
      return Point({
        position: cameras.toClip(world),
        world,
        normal: thread.normal,
        thread: d.vec2f(d.f32(i % COLS), d.f32(std.intdiv(i, COLS))),
        nap: thread.nap,
        open: thread.open,
        strain: thread.strain,
      });
    },
    pixelOf: ({ world, normal, thread, nap, open, strain }) => {
      'use gpu';
      const eye = cameras.current.$.position - world;
      const smooth = std.normalize(normal + d.vec3f(0, 0, 1e-5));
      const face = smooth * std.select(d.f32(-1), d.f32(1), std.dot(smooth, eye) >= 0);
      const row = thread.y % ROWS;
      // Where a pleat turns away, a sample may lie far past the thread it reads
      const clear = std.saturate(open);
      const up = HEM - row;
      // Past the top edge, where a sample may lie, the row is one of the strands of the other half
      if (up < BRAID && up > -0.5) {
        const woven = braid(thread, up);
        const cord = std.normalize(face + d.vec3f(std.cos(thread.x * 2.4 + up * 2) * 0.5, 0.2, 0));
        const bright = gold(world, cord, d.vec3f(0.7, 0.7, 0), clear);
        return d.vec4f(bright * std.mix(0.25, 1, woven.x), 1);
      }
      return d.vec4f(pile(world, face, thread, nap, clear, strain), 1);
    },
  });

  const strandCount = (COLS - 1) * STRANDS * HALVES;
  /** A point of strand `k`, `down` rows below the hem, between the two threads it hangs by. */
  const strandAt = (half: number, k: number, down: number) => {
    'use gpu';
    const c = std.intdiv(k, STRANDS);
    const t = d.f32(k % STRANDS) / STRANDS;
    const r = HEM + std.min(down, BENDS);
    const a = now.$[threadAt(c, r, half)].xyz;
    const b = now.$[threadAt(c + 1, r, half)].xyz;
    const near = 1 - std.smoothstep(0.03, 0.06, std.distance(a, b));
    return std.mix(a, b, t * near);
  };

  const fringe = passes.drawing({
    label: 'fringe',
    draw: (pass) => pass.draw(BENDS * 6, strandCount),
    Vertex: Bullion,
    at: (vertex, instance) => {
      'use gpu';
      const half = std.intdiv(instance, (COLS - 1) * STRANDS);
      const k = instance % ((COLS - 1) * STRANDS);
      const corner = vertex % 6;
      const across = std.select(d.f32(-1), d.f32(1), corner === 1 || corner === 2 || corner === 4);
      const low = d.u32(std.select(0, 1, corner >= 2 && corner !== 3));
      const down = std.intdiv(vertex, 6) + low;
      const here = strandAt(half, k, down);
      const above = strandAt(half, k, d.u32(std.max(d.i32(down) - 1, 0)));
      const below = strandAt(half, k, down + 1);
      const along = std.normalize(below - above + d.vec3f(0, -1e-4, 0));
      const eye = std.normalize(cameras.current.$.position - here);
      const right = std.normalize(std.cross(along, eye));
      const v = d.f32(down) / BENDS;
      const width = std.mix(0.0068, 0.0082, v);
      const world = here + right * (across * width);
      const c = std.intdiv(k, STRANDS);
      const thread = threads.$[threadAt(c, HEM, half)];
      return Bullion({
        position: cameras.toClip(world),
        world,
        normal: eye,
        right,
        at: d.vec2f(across, v),
        open: thread.open,
        seed: d.f32(k),
      });
    },
    cutout: ({ at, seed }) => {
      'use gpu';
      const end = 0.94 + 0.06 * std.sin(seed * 12.9);
      const tip = std.saturate((at.y - end + 0.05) / 0.05);
      return at.x * at.x + tip * tip > 1;
    },
    pixelOf: ({ world, normal, right, at, open, seed }) => {
      'use gpu';
      const round = std.sqrt(std.max(1 - at.x * at.x, 0));
      const twist = std.sin((at.y * 26 + at.x * 1.6 + seed) * 2);
      const face = std.normalize(
        normal * round + right * (at.x + twist * 0.3) + d.vec3f(0, twist * 0.35, 0),
      );
      const along = std.normalize(d.vec3f(0.35, -1, 0));
      const shade = std.mix(0.45, 1, round) * std.mix(0.62, 1, twist * 0.5 + 0.5);
      return d.vec4f(gold(world, face, along, std.mix(open, 1, 0.35)) * (shade * 1.25), 1);
    },
  });

  return { velvet, fringe, gold };
}

export type Velvet = ReturnType<typeof createVelvet>;
