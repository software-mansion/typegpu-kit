// Icing as a thin film on the donut: how thick it lies and in what colour, over the angles round
// the ring and round the tube, running wherever gravity pulls it as the donut turns

import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';

const TAU = Math.PI * 2;
/** Cells round the ring and round the tube. */
const SIZE = { ring: 256, tube: 128 };
const WORKGROUP = 8;
/** Seconds a step may take, and the most steps in a frame. */
const STEP = { longest: 1 / 360, most: 24 };
/** The donut's radii: the ring's, and the tube's once it has risen. */
export const RING = 1;
export const TUBE = 0.56;
/** The thickest icing gets. */
const THICKEST = 0.17;

/** What moves the film in one frame. Directions and points are in the donut's own space. */
export const Flow = d.struct({
  gravity: d.vec3f,
  /** Seconds in a step. */
  dt: d.f32,
  /** Where the stream lands, and how wide it is. */
  pour: d.vec3f,
  width: d.f32,
  color: d.vec3f,
  /** Thickness a second that the stream adds. */
  rate: d.f32,
  /** How freely it runs, 0 once it has set. */
  runny: d.f32,
  /** Share kept from the last step; 0 wipes the donut clean. */
  keep: d.f32,
});

/** The point of the torus at angles round the ring and tube, both in radians. */
export const onTorus = (ring: number, tube: number) => {
  'use gpu';
  const out = RING + TUBE * std.cos(tube);
  return d.vec3f(out * std.cos(ring), TUBE * std.sin(tube), out * std.sin(ring));
};

export function createIcing(root: TgpuRoot) {
  const flow = root.createUniform(Flow);
  const texture = () =>
    root
      .createTexture({ size: [SIZE.ring, SIZE.tube], format: 'rgba16float' })
      .$usage('storage', 'sampled');
  const film = texture();
  const spare = texture();
  const smooth = root.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
  });
  const read = film.createView(d.texture2d(d.f32));

  /** What crosses from `a` to `b`, `gap` apart, with gravity `pull` that way. */
  const crossing = (a: d.v4f, b: d.v4f, gap: number, pull: number, ease: number) => {
    'use gpu';
    const thick = (a.w + b.w) / 2;
    const push = pull - (0.35 * (b.w - a.w)) / gap;
    const most = (0.22 * gap) / std.max(flow.$.dt, 1e-5);
    const speed = std.clamp(flow.$.runny * ease * thick * thick * push, -most, most);
    const donor = std.select(b, a, speed > 0);
    // A thin film clings
    return donor * speed * std.smoothstep(0.018, 0.045, donor.w);
  };

  const kernel = (from: typeof film, to: typeof film) => {
    const source = from.createView(d.texture2d(d.f32));
    const target = to.createView(d.textureStorage2d('rgba16float', 'write-only'));
    /** Colour times thickness, and thickness. */
    const at = (cell: d.v2i) => {
      'use gpu';
      const size = d.vec2i(SIZE.ring, SIZE.tube);
      return std.textureLoad(source.$, (cell + size) % size, 0);
    };

    return root.createComputePipeline({
      compute: tgpu.computeFn({
        workgroupSize: [WORKGROUP, WORKGROUP],
        in: { gid: d.builtin.globalInvocationId },
      })(({ gid }) => {
        'use gpu';
        if (gid.x >= SIZE.ring || gid.y >= SIZE.tube) return;
        const cell = d.vec2i(gid.xy);
        const turn = d.f32(TAU / SIZE.ring);
        const roll = d.f32(TAU / SIZE.tube);
        const ring = (d.f32(gid.x) + 0.5) * turn;
        const tube = (d.f32(gid.y) + 0.5) * roll;
        const out = RING + TUBE * std.cos(tube);

        const g = flow.$.gravity;
        const round = d.vec3f(-std.sin(ring), 0, std.cos(ring));
        const up = d.vec3f(
          -std.sin(tube) * std.cos(ring),
          std.cos(tube),
          -std.sin(tube) * std.sin(ring),
        );
        const normal = std.normalize(
          onTorus(ring, tube) - d.vec3f(std.cos(ring), 0, std.sin(ring)) * RING,
        );
        // It runs in fingers: some ways down the side are easier than others
        const finger = 0.5 + 0.5 * std.sin(ring * 13 + 2.4 * std.sin(ring * 5 + 1));
        const ease = 0.25 + 1.5 * finger * finger;

        const here = at(cell);
        const along = out * turn;
        const over = TUBE * roll;
        const east = crossing(here, at(cell + d.vec2i(1, 0)), along, std.dot(g, round), ease);
        const west = crossing(at(cell - d.vec2i(1, 0)), here, along, std.dot(g, round), ease);
        const pull = std.dot(g, up);
        const north = crossing(here, at(cell + d.vec2i(0, 1)), over, pull, ease);
        const south = crossing(at(cell - d.vec2i(0, 1)), here, over, pull, ease);
        const above = RING + TUBE * std.cos(tube + roll / 2);
        const below = RING + TUBE * std.cos(tube - roll / 2);
        let next =
          here -
          ((east - west) / along + (north * above - south * below) / (out * over)) * flow.$.dt;

        const away = std.distance(onTorus(ring, tube), flow.$.pour) / flow.$.width;
        const landed = flow.$.rate * flow.$.dt * std.exp(-away * away * 2);
        next = next + d.vec4f(flow.$.color, 1) * landed;
        // Fresh icing covers what it lands on, rather than mixing with it
        next = std.mix(next, d.vec4f(flow.$.color, 1) * next.w, std.saturate(landed * 25));

        // What hangs too thick lets go
        const hanging = std.saturate(std.dot(normal, g));
        const limit = THICKEST - 0.05 * hanging;
        const kept = std.min(next.w, limit) / std.max(next.w, 1e-4);
        next = next * kept * flow.$.keep;
        std.textureStore(target.$, gid.xy, std.max(next, d.vec4f()));
      }),
    });
  };
  const there = kernel(film, spare);
  const back = kernel(spare, film);

  return {
    flow,
    /** Steps that a frame of `dt` seconds takes: even, so the film ends where the scene reads it. */
    stepsOf: (dt: number) =>
      Math.min(STEP.most, 2 * Math.max(1, Math.ceil(dt / STEP.longest / 2 - 0.01))),

    /** Colour times thickness and thickness at angles round the ring and the tube, in radians. */
    at: (ring: number, tube: number) => {
      'use gpu';
      return std.textureSampleLevel(read.$, smooth.$, d.vec2f(ring, tube) / TAU, 0);
    },

    /** Runs the film for a frame. */
    prepare(pass: TgpuComputePass, steps: number) {
      for (let k = 0; k < steps; k++) {
        pass.setPipeline(k % 2 ? back : there);
        pass.dispatchWorkgroups(SIZE.ring / WORKGROUP, SIZE.tube / WORKGROUP);
      }
    },
  };
}

export type Icing = ReturnType<typeof createIcing>;
