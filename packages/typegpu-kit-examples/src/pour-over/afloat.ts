import { instances, materials, type MeshPool } from '@typegpu/kit';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { hex, SLOPE, uvOf } from './relief.ts';
import { boat, BOAT, boatman, hat, head, house, oar, paintOf } from './shapes.ts';
import { STEP } from './flow.ts';
import { HOME, LOST } from './story.ts';
import type { Water } from './water.ts';

/** Something that stands on the grounds until the water lifts it. */
const Body = d.struct({
  at: d.vec2f,
  velocity: d.vec2f,
  yaw: d.f32,
  spin: d.f32,
  height: d.f32,
  rising: d.f32,
  /** Slopes it leans along, x and z. */
  lean: d.vec2f,
  /** From 0 on the ground to 1 afloat, and the longest it has floated since the brew began. */
  afloat: d.f32,
  sailed: d.f32,
  /** Seconds the stream has just been on it, which fade as it moves on, and the most there were. */
  under: d.f32,
  struck: d.f32,
  /** From 0 to 1 once it has been struck for long enough. */
  wrecked: d.f32,
});

/** The boatman's part in the story. */
export const Act = d.struct({
  time: d.f32,
  /** From 0 to 1: looking up at what is coming, and wearing his hat. */
  look: d.f32,
  hat: d.f32,
  /** Turning from his house back to the lens. */
  back: d.f32,
  /** Moves both back home, from 0 to 1. */
  home: d.f32,
});

/** Rows of the two bodies. */
export const [BOATED, HOUSED] = [0, 1];
/** How much larger than their models they stand. */
const SIZE = { boat: 1.34, house: 1.24 };
/** Where each starts and which way it points. */
const START = tgpu.const(d.arrayOf(d.vec3f, 2), [HOME.boat, HOME.house]);
/** Half the length of each, and how deep it sits in water. */
const BUILD = tgpu.const(d.arrayOf(d.vec2f, 2), [
  d.vec2f(BOAT.half * SIZE.boat, 0.014),
  d.vec2f(0.15 * SIZE.house, 0.06),
]);

/** How near their middles may come. */
const APART = 0.64;
/** Half the house's length and depth. */
const WALLS = d.vec2f(0.125 * SIZE.house, 0.095 * SIZE.house);

/** The boat's inside and the strake along its side. */
const PLANKS = hex(0xc98d52);
const STRAKE = hex(0xd8391c);

const Thing = instances.define('Thing', {
  /** How brightly its lamps burn. */
  device: { lit: d.f32 },
  transform: 'device',
  material: (pixel) => {
    'use gpu';
    const uv = pixel.point.uv;
    const paint = paintOf(uv);
    let color = paint.xyz;
    // A red strake under the gunwale outside, bare planks inside
    if (d.u32(uv.x) === 5) {
      const v = 1 - uv.y;
      if (v > 0.52 && v < 0.98) {
        color = PLANKS * (0.8 + 0.2 * std.step(0.12, std.fract(v * 13)));
      } else if (v < 0.17 || (v > 0.33 && v < 0.5)) {
        color = d.vec3f(STRAKE);
      }
    }
    if (paint.w > 1) {
      const lamp = materials.matte(color * std.mix(0.12, 0.4, pixel.instance.lit));
      lamp.emission = color * (3.4 * pixel.instance.lit);
      return lamp;
    }
    return materials.glossy(color, paint.w);
  },
});

/** Turns `b` first, then `a`. */
const turned = (a: d.v4f, b: d.v4f) => {
  'use gpu';
  return d.vec4f(
    a.xyz * b.w + b.xyz * a.w + std.cross(a.xyz, b.xyz),
    a.w * b.w - std.dot(a.xyz, b.xyz),
  );
};
const around = (axis: d.v3f, angle: number) => {
  'use gpu';
  return d.vec4f(axis * std.sin(angle / 2), std.cos(angle / 2));
};

/** Turns a way over the ground into a body's own: along it, and across. */
const intoBody = (way: d.v2f, yaw: number) => {
  'use gpu';
  const ahead = d.vec2f(std.cos(yaw), -std.sin(yaw));
  return d.vec2f(std.dot(way, ahead), way.x * ahead.y - way.y * ahead.x);
};

/** The way over the ground towards the lens. */
const LENS = d.vec2f(0.05, 1);

/** How far a head on a body that points to `yaw` turns to look along a way, as far as necks go. */
const towards = (way: d.v2f, yaw: number) => {
  'use gpu';
  const turn = (std.atan2(-way.y, way.x) - yaw) / (2 * Math.PI);
  return std.clamp((turn - std.round(turn)) * 2 * Math.PI, -1.7, 1.7);
};

/** The boat with its boatman and the farmhouse, moved by the water under them. */
export function createAfloat(root: TgpuRoot, pool: MeshPool, water: Water) {
  const things = instances.create(root, pool, { kind: Thing, capacity: 8 });
  const [HULL, MAN, CROWN, HAT, NEAR, FAR, WALLED] = [
    boat(),
    boatman(),
    head(),
    hat(),
    oar(),
    oar(),
    house(),
  ].map((shape) => things.slotOf(things.add(pool.add(shape), { lit: 1 })));
  const bodies = root.createMutable(
    d.arrayOf(Body, 2),
    [HOME.boat, HOME.house].map(({ x, y, z }) =>
      Body({
        at: d.vec2f(x, y),
        velocity: d.vec2f(),
        yaw: z,
        spin: 0,
        height: 0,
        rising: 0,
        lean: d.vec2f(),
        afloat: 0,
        sailed: 0,
        under: 0,
        struck: 0,
        wrecked: 0,
      }),
    ),
  );
  const act = root.createUniform(Act, { time: 0, look: 0, hat: 0, back: 0, home: 1 });

  /** Height that holds a body up at a place: the ground, or water less its draught. */
  const heldAt = (place: d.v2f, draught: number) => {
    'use gpu';
    const shape = water.shapeAt(uvOf(place));
    return std.max(shape.x, shape.y - draught);
  };

  const float = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const before = [d.vec2f(bodies.$[BOATED].at), d.vec2f(bodies.$[HOUSED].at)];
      for (let k = 0; k < 2; k++) {
        const body = Body(bodies.$[k]);
        const home = START.$[k];
        const half = BUILD.$[k].x;
        const draught = BUILD.$[k].y;
        if (act.$.home > 0) {
          const back = std.min(1, act.$.home * 0.12);
          body.at = std.mix(body.at, home.xy, back);
          // The short way round, however often it has spun
          const turns = (body.yaw - home.z) / (2 * Math.PI);
          body.yaw = home.z + (turns - std.round(turns)) * (2 * Math.PI * (1 - back));
          body.velocity *= 1 - back;
          body.spin *= 1 - back;
          body.sailed *= 1 - back;
          body.under *= 1 - back;
          body.struck *= 1 - back;
          body.wrecked *= 1 - back;
        }
        const ahead = d.vec2f(std.cos(body.yaw), -std.sin(body.yaw));
        const beside = d.vec2f(-ahead.y, ahead.x);
        const bow = body.at + ahead * half * 0.8;
        const stern = body.at - ahead * half * 0.8;
        const port = body.at + beside * half * 0.45;
        const board = body.at - beside * half * 0.45;
        const held = d.vec4f(
          heldAt(bow, draught),
          heldAt(stern, draught),
          heldAt(port, draught),
          heldAt(board, draught),
        );
        const here = water.shapeAt(uvOf(body.at));
        const middle = heldAt(body.at, draught);
        const support = std.max(middle, (held.x + held.y + held.z + held.w) * 0.25);
        const deep = here.y - here.x;
        const afloat = std.smoothstep(draught * 0.8, draught * 1.2 + 0.015, deep);
        body.afloat = std.mix(body.afloat, afloat, 0.2);
        body.sailed += afloat * STEP;

        // The current carries it, turns it and lets it go aground
        const flowBow = water.driftAt(uvOf(bow)).xy;
        const flowStern = water.driftAt(uvOf(stern)).xy;
        const current = (flowBow + flowStern + water.driftAt(uvOf(body.at)).xy) / 3;
        body.velocity += (current * 1.25 - body.velocity) * (STEP * 4 * afloat);
        const steep = d.vec2f(ahead * (held.y - held.x) + beside * (held.w - held.z) * 1.6);
        const slides = std.saturate(std.length(steep) * 3 - 0.5);
        body.velocity += steep * (STEP * std.mix(1.6 * slides, 3, afloat));
        // Once it is knocked off its footing, dry ground no longer holds it
        const footing = std.select(d.f32(9), d.f32(1.6), body.struck > LOST);
        body.velocity *= 1 - STEP * std.mix(footing, 0.35, afloat);
        const twist = std.dot(flowBow - flowStern, beside) / (half * 1.6);
        body.spin += (-twist * 1.3 - body.spin) * (STEP * 3 * afloat);
        body.spin *= 1 - STEP * std.mix(10, 0.2, afloat);

        // The stream itself, should it be aimed at one, throws it aside
        const hit = body.at - water.pour.$.at;
        const near = std.length(hit);
        const struck = std.exp(-(near * near) / 0.06) * water.pour.$.flow;
        body.velocity += (hit / std.max(near, 0.02)) * (struck * STEP * 5.5);
        body.spin += struck * STEP * std.select(d.f32(5), d.f32(16), k === HOUSED);
        // A careful circle passes it by, and a stream that stays on it has been aimed
        const onto = std.exp(-(near * near) / (half * half * 1.6)) * water.pour.$.flow;
        body.under += (onto - body.under * 1.2) * STEP;
        body.struck = std.max(body.struck, body.under);
        if (body.struck > LOST) body.wrecked = std.min(1, body.wrecked + STEP * 1.1);
        body.rising -= struck * STEP * 5;

        // The paper keeps it in, and the two keep apart
        const edge = std.min(0.97 + std.max(0, here.y) / SLOPE, 1.05) - half * 0.95;
        const out = std.length(body.at);
        if (out > edge) {
          body.velocity -= (body.at / out) * ((out - edge) * STEP * 40);
        }
        const other = before[1 - k];
        const apart = body.at - other;
        const gap = std.length(apart);
        if (gap < APART) {
          body.velocity += (apart / std.max(gap, 0.01)) * ((APART - gap) * STEP * 40);
        }
        body.at += body.velocity * STEP;
        body.yaw += body.spin * STEP;

        // It heaves and leans with what holds it
        const lift = support - body.height;
        body.rising += (lift * 130 - body.rising * 15) * STEP;
        body.height = std.max(body.height + body.rising * STEP, middle - 0.012);
        const steepest = std.select(d.f32(0.45), d.f32(0.24), k === HOUSED);
        const lean = d.vec2f((held.x - held.y) / (half * 1.6), (held.z - held.w) / (half * 0.9));
        body.lean +=
          (std.clamp(lean, d.vec2f(-steepest), d.vec2f(steepest)) - body.lean) * (STEP * 7);
        bodies.$[k] = Body(body);
      }
    }),
  });

  const rows = things.gpu.device;
  /** Stands a part on a body: `at` in the body's own space. */
  const put = (row: number, body: d.Infer<typeof Body>, at: d.v3f, turn: d.v4f, size: number) => {
    'use gpu';
    const upright = turned(
      around(d.vec3f(0, 1, 0), body.yaw),
      turned(
        around(d.vec3f(0, 0, 1), std.atan(body.lean.x)),
        around(d.vec3f(1, 0, 0), -std.atan(body.lean.y)),
      ),
    );
    const off = instances.rotate(upright, at * size);
    rows.$[row].position = d.vec3f(body.at.x, body.height, body.at.y) + off;
    rows.$[row].rotation = turned(upright, turn);
    rows.$[row].scale = d.vec3f(size);
  };

  const seat = d.vec3f(-0.02, -0.018, 0);
  const pose = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const time = act.$.time;
      const still = d.vec4f(0, 0, 0, 1);
      const hull = Body(bodies.$[BOATED]);
      hull.lean += d.vec2f(std.sin(time * 1.9), std.sin(time * 2.6 + 1)) * (0.05 * hull.afloat);
      // The keel rests on the ground, so the boat stands as high as its hull is deep
      hull.height += BOAT.deep * SIZE.boat + 0.014 * (1 - hull.afloat);
      put(HULL, hull, d.vec3f(), still, SIZE.boat);

      const stroke = time * 4.4;
      // He turns his head to the lens as he looks up, and after his house once it has sailed
      const home = Body(bodies.$[HOUSED]);
      const stare = std.smoothstep(0, 0.4, home.wrecked);
      const rowing = hull.afloat * (1 - stare * 0.85);
      const lean = std.sin(stroke) * 0.24 * rowing;
      put(MAN, hull, seat, around(d.vec3f(0, 0, 1), -lean), SIZE.boat);
      const neck = seat + d.vec3f(std.sin(lean) * 0.14, 0.142, 0);
      const glance = std.sin(time * 0.9) * std.sin(time * 0.5 + 1) * 0.7;
      const nod = turned(
        around(
          d.vec3f(0, 1, 0),
          std.mix(
            std.mix(glance, towards(LENS, hull.yaw), act.$.look),
            std.mix(
              towards(home.at - hull.at, hull.yaw),
              towards(LENS, hull.yaw),
              std.smoothstep(0, 1, act.$.back),
            ),
            stare,
          ),
        ),
        around(
          d.vec3f(0, 0, 1),
          std.mix(std.mix(-0.05, 0.5, act.$.look), std.mix(0.12, 0.5, act.$.back), stare) -
            lean * 0.5,
        ),
      );
      put(CROWN, hull, neck, nod, SIZE.boat);
      // The hat comes up from behind him in an arc and lands on his crown
      const on = act.$.hat;
      const crown = neck + instances.rotate(nod, d.vec3f(-0.006, 0.062, 0));
      const from = seat + d.vec3f(-0.185, 0.03, -0.015);
      const fly = std.mix(from, crown, on) + d.vec3f(0, std.sin(on * Math.PI) * 0.11, 0);
      const flip = around(d.vec3f(0, 0, 1), (1 - on) * 2.4);
      put(HAT, hull, fly, turned(nod, flip), SIZE.boat);

      // Oars held clear of the dry ground, then rowed
      const sweep = std.cos(stroke) * 0.5 * rowing;
      const dip = std.mix(-0.2, 0.22 + std.sin(stroke) * 0.17, rowing);
      const lock = d.vec3f(0.054, 0.036, BOAT.beam * 0.92);
      const left = turned(around(d.vec3f(0, 1, 0), sweep), around(d.vec3f(1, 0, 0), dip));
      put(NEAR, hull, lock, left, SIZE.boat);
      const right = turned(
        around(d.vec3f(0, 1, 0), Math.PI - sweep),
        around(d.vec3f(1, 0, 0), dip),
      );
      put(FAR, hull, lock * d.vec3f(1, 1, -1), right, SIZE.boat);

      home.lean += d.vec2f(std.sin(time * 1.3), std.sin(time * 1.7)) * (0.07 * home.afloat);
      // It ends up crooked, its lamps out after a last flicker
      const wrecked = std.smoothstep(0, 1, home.wrecked);
      home.lean += d.vec2f(0.3, -0.2) * wrecked;
      const flicker = std.step(0, std.sin(time * 41) + std.sin(time * 67));
      rows.$[WALLED].lit = std.select(1 - wrecked, flicker, wrecked > 0.02 && wrecked < 0.98);
      put(WALLED, home, d.vec3f(0, 0.012, 0), still, SIZE.house);
    }),
  });

  /** How far a place is outside the hull, in world units. */
  const besideHull = (place: d.v2f) => {
    'use gpu';
    const hull = bodies.$[BOATED];
    const along = intoBody(place - hull.at, hull.yaw) / d.vec2f(BOAT.half, BOAT.beam);
    return (std.length(along) / SIZE.boat - 1) * (BOAT.beam * SIZE.boat);
  };

  /**
   * How far a place is outside the hull or the walls of whatever floats nearest, in world units,
   * and how much that floats.
   */
  const besideAt = (place: d.v2f) => {
    'use gpu';
    const hull = bodies.$[BOATED];
    const walls = bodies.$[HOUSED];
    const off = std.abs(intoBody(place - walls.at, walls.yaw)) - WALLS;
    const square = std.length(std.max(off, d.vec2f())) + std.min(0, std.max(off.x, off.y));
    const nearHull = besideHull(place);
    if (nearHull < square) return d.vec2f(nearHull, hull.afloat);
    return d.vec2f(square, walls.afloat);
  };

  return {
    act,
    besideAt,
    besideHull,
    bodies,
    renderer: things.renderer(),
    step(pass: TgpuComputePass) {
      float.with(pass).dispatchWorkgroups(1);
    },
    /** Stands every part where its body is now. */
    prepare(pass: TgpuComputePass) {
      pose.with(pass).dispatchWorkgroups(1);
    },
    things,
  };
}

export type Afloat = ReturnType<typeof createAfloat>;
