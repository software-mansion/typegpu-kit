import { passes, pipelines } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import type { BeachParts } from './beach.ts';
import type { EveningParts } from './evening.ts';

/** Metres of half the crab's back, and of the shell's radius. */
const CRAB = 0.084;
const SHELL = 0.036;
/** Metres of ground round each that its drawing covers, beside its shadow. */
const ROOM = { crab: 0.27, shell: 0.085 };
/** Metres over the beach that everything stays under. */
const TALL = 0.2;
/** The longest shadow drawn, in metres. */
const SHADOW = 0.75;
const CORAL = d.vec3f(0.78, 0.13, 0.035);
const CREAM = d.vec3f(0.9, 0.66, 0.5);

const State = d.struct({
  /** Where the crab stands, which way it faces in radians, and how far through a stride it is. */
  at: d.vec2f,
  facing: d.f32,
  stride: d.f32,
  /** Where the shell lies, how high, and which way it is turned. */
  shell: d.vec2f,
  lift: d.f32,
  turned: d.f32,
  /** 1 to draw the crab, and the shell. */
  shown: d.vec2f,
  /** How far its claws are raised. */
  cheer: d.f32,
});

const Hit = d.struct({ far: d.f32, kind: d.f32 });

const capsule = (p: d.v3f, a: d.v3f, b: d.v3f, radius: number) => {
  'use gpu';
  const along = b - a;
  const t = std.saturate(std.dot(p - a, along) / std.dot(along, along));
  return std.length(p - a - along * t) - radius;
};

const oval = (p: d.v3f, size: d.v3f) => {
  'use gpu';
  const k = std.length(p / size);
  return (k * (k - 1)) / std.max(std.length(p / (size * size)), 1e-3);
};

const blended = (a: number, b: number, soft: number) => {
  'use gpu';
  const k = std.saturate(0.5 + (0.5 * (b - a)) / soft);
  return std.mix(b, a, k) - soft * k * (1 - k);
};

const turn = (p: d.v2f, angle: number) => {
  'use gpu';
  const c = std.cos(angle);
  const s = std.sin(angle);
  return d.vec2f(p.x * c + p.y * s, p.y * c - p.x * s);
};

/** A scallop at `p`, in units of its radius, its hinge down y. */
const scallop = (p: d.v3f) => {
  'use gpu';
  const q = p.xy + d.vec2f(0, 0.75);
  const angle = std.atan2(q.x, q.y);
  const reach = 1.62 * std.sqrt(std.saturate(std.cos(angle * 1.45))) + 0.02;
  const rib = std.cos(angle * 13);
  const out = std.length(q) / std.max(reach, 0.05);
  const dome =
    0.62 * std.sqrt(std.saturate(1 - out * out)) * (0.55 + 0.45 * out) + rib * 0.03 * out;
  const rim = (std.length(q) - reach) * 0.6;
  return std.max(std.max((p.z - dome) * 0.5, -p.z - 0.05), rim);
};

/** A small crab, its shell and their shadows, traced in the sun over the beach. */
export function createCrab(
  root: TgpuRoot,
  beach: BeachParts,
  evening: EveningParts,
  /** The water's depth in y. */
  water: { readonly $: d.texture2d<d.F32> },
) {
  const smooth = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const state = root.createUniform(State);

  /** The crab at `p`, in units of half its back, facing up y. */
  const crab = (p: d.v3f) => {
    'use gpu';
    const side = std.select(d.f32(-1), d.f32(1), p.x > 0);
    const q = d.vec3f(std.abs(p.x), p.yz);
    let far = oval(q - d.vec3f(0, 0, 0.62), d.vec3f(1, 0.74, 0.4));
    for (const i of std.range(0, 4)) {
      const leg = d.f32(i);
      const swing = std.sin(state.$.stride + leg * 2.1 + side * 1.6);
      const raise = std.max(0, std.cos(state.$.stride + leg * 2.1 + side * 1.6));
      const y = 0.42 - leg * 0.36;
      const knee = d.vec3f(1.42 + swing * 0.12, y * 1.5, 1 + raise * 0.12);
      const foot = d.vec3f(2.05 + swing * 0.3, y * 2.15, raise * 0.3);
      const thigh = capsule(q, d.vec3f(0.7, y, 0.55), knee, 0.12);
      far = blended(far, std.min(thigh, capsule(q, knee, foot, 0.075)), 0.1);
    }
    const lifted = state.$.cheer * 0.7;
    const elbow = d.vec3f(1.22, 1.02, 0.55 + lifted * 0.5);
    const large = std.select(d.f32(0.88), d.f32(1.16), side > 0);
    far = blended(far, capsule(q, d.vec3f(0.68, 0.5, 0.55), elbow, 0.15), 0.12);
    const hand = q - d.vec3f(0.98, 1.52 + lifted * 0.2, 0.6 + lifted);
    let claw = oval(hand, d.vec3f(0.33, 0.5, 0.26) * large);
    far = blended(far, capsule(q, elbow, q - hand - d.vec3f(0, 0.34, 0), 0.13), 0.1);
    const gap = std.abs(hand.x + 0.06) - std.max(0, hand.y - 0.02) * 0.34;
    claw = std.max(claw, -std.max(gap, -hand.y));
    far = blended(far, claw, 0.05);
    far = std.min(far, capsule(q, d.vec3f(0.3, 0.6, 0.75), d.vec3f(0.34, 0.78, 1.12), 0.06));
    const eye = std.length(q - d.vec3f(0.34, 0.8, 1.2)) - 0.15;
    return Hit({ far: std.min(far, eye), kind: std.select(d.f32(0), d.f32(1), eye < far) });
  };

  /** What stands at a point of the beach, in metres. */
  const scene = (p: d.v3f) => {
    'use gpu';
    let hit = Hit({ far: 1, kind: 0 });
    if (state.$.shown.x > 0.5) {
      const q = d.vec3f(turn(p.xy - state.$.at, state.$.facing), p.z) / CRAB;
      const at = crab(q);
      hit = Hit({ far: at.far * CRAB, kind: at.kind });
    }
    if (state.$.shown.y > 0.5) {
      const q = d.vec3f(turn(p.xy - state.$.shell, state.$.turned), p.z - state.$.lift) / SHELL;
      const far = scallop(q) * SHELL;
      if (far < hit.far) {
        hit = Hit({ far, kind: 2 });
      }
    }
    return Hit(hit);
  };

  const Vertex = d.struct({ position: d.vec4f, p: d.vec2f });

  return {
    state,
    drawing: passes.drawing({
      label: 'crab',
      Vertex,
      at: (index, instance) => {
        'use gpu';
        const corner = d.vec2f(d.f32(index & 1), d.f32(index >>> 1)) * 2 - 1;
        const alone = instance === 1;
        const sun = evening.uniform.$.sun;
        // As far over from the sun as the tallest part's shadow falls
        const top = std.select(d.f32(TALL * 0.85), d.f32(SHELL * 0.7), alone);
        const thrown = std.normalize(sun.xy) * -std.min((top * std.length(sun.xy)) / sun.z, SHADOW);
        const middle = std.select(state.$.at, state.$.shell, alone) + thrown * 0.5;
        // One quad holds both while the crab carries the shell
        const near =
          std.length(state.$.shell - state.$.at) < ROOM.crab * 0.8 && state.$.shown.x > 0.5;
        const shown = std.select(state.$.shown.y > 0.5 && !near, state.$.shown.x > 0.5, !alone);
        const room = std.select(d.f32(ROOM.crab), d.f32(ROOM.shell), alone) + std.abs(thrown) * 0.5;
        const p = middle + corner * std.select(d.vec2f(), room, shown);
        return Vertex({ position: beach.project(d.vec3f(p, 0)), p });
      },
      pixelOf: ({ p }) => {
        'use gpu';
        const eye = d.vec3f(0, beach.uniform.$.eye);
        const ray = std.normalize(d.vec3f(p, 0) - eye);
        const start = d.vec3f(p, 0) + ray * (TALL / ray.z);
        const length = TALL / -ray.z;
        let far = d.f32(0);
        let hit = Hit({ far: 1, kind: 0 });
        // How near the ray came to what it missed, and where, to soften the edge by a pixel
        let closest = d.f32(1);
        let nearest = d.f32(0);
        for (const _ of std.range(0, 56)) {
          hit = scene(start + ray * far);
          if (hit.far < closest) {
            closest = hit.far;
            nearest = far;
          }
          if (hit.far < 0.00012 || far > length) {
            break;
          }
          far += hit.far * 0.8;
        }

        const sun = evening.uniform.$.sun;
        const covered = std.saturate(1 - closest / (beach.uniform.$.pixel * 0.9));
        const missed = far > length;
        far = std.select(far, nearest, missed && covered > 0.02);
        const at = start + ray * std.min(far, length);
        // Toward the sun, for the shadow on the crab and on the sand
        let lit = d.f32(1);
        let along = d.f32(0.003);
        for (const _ of std.range(0, 30)) {
          const spare = scene(at + sun * along).far;
          lit = std.min(lit, std.saturate(0.5 + (spare / along) * 9));
          along += std.clamp(spare, 0.0022, 0.05);
          // In full shadow, or past everything that could throw one
          if (lit <= 0 || at.z + sun.z * along > TALL) {
            break;
          }
        }
        const deep = std.textureSampleLevel(water.$, smooth.$, beach.uvAt(p), 0).y;
        if (missed && covered <= 0.02) {
          const under = std.saturate(1 - scene(d.vec3f(p, 0.004)).far / 0.012);
          const shade = std.max((1 - lit) * 0.6, under * 0.4) * std.exp(-deep * 45);
          return d.vec4f(evening.uniform.$.skylight * 0.05 * shade, shade);
        }

        const e = 0.0004;
        const normal = std.normalize(
          d.vec3f(
            scene(at + d.vec3f(e, 0, 0)).far - scene(at - d.vec3f(e, 0, 0)).far,
            scene(at + d.vec3f(0, e, 0)).far - scene(at - d.vec3f(0, e, 0)).far,
            scene(at + d.vec3f(0, 0, e)).far - scene(at - d.vec3f(0, 0, e)).far,
          ),
        );
        let albedo = std.mix(CORAL, CREAM, std.smoothstep(0.35, -0.5, normal.z) * 0.6);
        albedo = std.mix(albedo * 1.25, albedo * 0.75, std.saturate(at.z / (CRAB * 1.1)));
        // Its shell is rough and freckled
        const back = turn(at.xy - state.$.at, state.$.facing) / CRAB;
        const freckles = perlin2d.sample(back * 7) * 0.5 + perlin2d.sample(back * 17 + 3) * 0.4;
        albedo *= 1 + freckles * 0.7;
        let gloss = 0.2 + 0.2 * std.saturate(freckles + 0.5);
        if (hit.kind === 1) {
          albedo = d.vec3f(0.012);
          gloss = 1.6;
        }
        if (hit.kind === 2) {
          const q = turn(at.xy - state.$.shell, state.$.turned) / SHELL + d.vec2f(0, 0.75);
          const bands = std.smoothstep(-0.2, 0.3, std.sin(std.length(q) * 9 + 1));
          albedo = std.mix(d.vec3f(0.92, 0.82, 0.74), d.vec3f(0.92, 0.25, 0.17), bands * 0.8);
          gloss = 0.2;
        }
        const facing = std.saturate(std.dot(normal, sun)) * lit;
        const open = 0.45 + 0.55 * std.saturate(normal.z);
        const halfway = std.normalize(sun - ray);
        const shine = std.pow(std.saturate(std.dot(normal, halfway)), 50) * gloss * lit;
        const edge = std.pow(1 - std.saturate(std.dot(normal, ray * -1)), 3) * 0.12;
        const color =
          albedo *
            (evening.uniform.$.sunlight * facing * 0.75 + evening.uniform.$.skylight * open * 1.3) +
          evening.uniform.$.sunlight * shine +
          evening.uniform.$.low * edge;
        // Water over it takes it into its own colour
        const drowned = 0.75 * (1 - std.exp(-std.max(0, deep - at.z) * 40));
        const share = std.select(d.f32(1), covered, missed) * (1 - drowned);
        return d.vec4f(color * share, share);
      },
      blend: pipelines.blend.over,
      primitive: { topology: 'triangle-strip' },
      draw: (pass) => pass.draw(4, 2),
    }),
  };
}

export type Crab = ReturnType<typeof createCrab>;
