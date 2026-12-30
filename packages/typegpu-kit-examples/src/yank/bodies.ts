// The icons as rigid bodies: one workgroup steps them all, a thread each, in the same step as the
// cloth, so their feet feel exactly the cloth that is under them

import { d, std, tgpu, type TgpuComputePass, type TgpuMutable, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import {
  Bodies,
  Body,
  COUNT,
  FLOOR,
  GRAVITY,
  homeOf,
  PHONE,
  PHONE_HALF,
  roundRect,
  Shape,
  shapes as shapeRows,
  slabOut,
  THINGS,
  turned,
  unturned,
} from './stage.ts';

/** Contacts one body keeps in a step. */
const TOUCHES = 30;
/** Rounds of impulses in a step. */
const ROUNDS = 6;
/** Friction of glass, of the floor and of the things against each other. */
const RUB = { glass: 0.32, floor: 0.5, things: 0.35 };
/** How deep a contact rests, in metres, and how fast a deeper one is pushed out, per second. */
const REST = { slop: 0.0004, rate: 45, fastest: 0.5 };
/** Share of a knock given back, for knocks faster than `above`, in metres per second. */
const BOUNCE = { share: 0.22, above: 0.35 };
/**
 * The coin's rim catches the cloth on one side, which twists it: the cloth's speed it takes, and
 * how fast it is spun up and to, in radians per second.
 */
const TWIST = { above: 1.6, rate: 300, spin: 36 };
/** How strongly the things are drawn to where they hover, and held upright there. */
const HOVER = { pull: 90, damp: 15, turn: 110, steady: 18 };

const Touch = d.struct({
  /** From this body's middle to the contact. */
  arm: d.vec3f,
  deep: d.f32,
  /** Out of the other surface, towards this body. */
  normal: d.vec3f,
  rub: d.f32,
  /** The other surface's velocity, or the arm of the other body. */
  drift: d.vec3f,
  /** The other body, or -1 for what stands still. */
  other: d.i32,
  /** The impulse so far, along the surface and in `pressed` into it. */
  dragged: d.vec3f,
  pressed: d.f32,
  bounce: d.f32,
});

const V3s = d.arrayOf(d.vec3f, COUNT);
const speeds = tgpu.workgroupVar(V3s);
const spins = tgpu.workgroupVar(V3s);
const touches = tgpu.privateVar(d.arrayOf(Touch, TOUCHES));
const touching = tgpu.privateVar(d.u32);

/** Everything at home, a hair above the cloth. */
export const standing = () =>
  THINGS.map((thing) => ({
    position: d.vec3f(...homeOf(thing)),
    upright: 1,
    turn: d.vec4f(0, 0, 0, 1),
    velocity: d.vec3f(),
    load: thing.mass * GRAVITY,
    spin: d.vec3f(),
    knock: 0,
  }));

export function createBodies(root: TgpuRoot): TgpuMutable<typeof Bodies> {
  return root.createMutable(Bodies, standing());
}

const keep = (
  arm: d.v3f,
  deep: number,
  normal: d.v3f,
  rub: number,
  drift: d.v3f,
  other: number,
  closing: number,
) => {
  'use gpu';
  if (touching.$ >= TOUCHES) return;
  touches.$[touching.$] = Touch({
    arm,
    deep,
    normal,
    rub,
    drift,
    other,
    dragged: d.vec3f(),
    pressed: 0,
    bounce: std.select(d.f32(0), closing * BOUNCE.share, closing > BOUNCE.above),
  });
  touching.$ += 1;
};

/**
 * Point `k` of a shape's rim, 0 to 7: the end of each round corner that is lowest along `down`,
 * both in the shape's own axes, spread a little so a disc also stands and lies flat.
 */
const rimAt = (shape: d.InferGPU<typeof Shape>, down: d.v3f, k: number) => {
  'use gpu';
  const side = d.vec2f(
    std.select(d.f32(-1), 1, (k & 1) === 1),
    std.select(d.f32(-1), 1, (k & 2) === 2),
  );
  const face = std.select(d.f32(-1), 1, (k & 4) === 4);
  const lean = down.xy + side * 0.12;
  const low = lean / std.max(std.length(lean), 1e-6);
  return d.vec3f(side * (shape.half.xy - shape.corner) + low * shape.corner, face * shape.half.z);
};

export function createSolver(root: TgpuRoot, bodies: TgpuMutable<typeof Bodies>, cloth: Cloth) {
  const { moment, underfoot, shapes } = cloth;
  shapes.write(shapeRows);

  /** Adds what one point of a body rests on. */
  const rest = (position: d.v3f, arm: d.v3f, velocity: d.v3f) => {
    'use gpu';
    const now = moment.$;
    const p = position + arm;
    const up = d.vec3f(0, 1, 0);
    const reach = std.max(-velocity.y * now.dt, 0) + 0.0015;
    if (p.y > -0.05 && roundRect(p.xz, PHONE_HALF, PHONE.corner) < 0.001) {
      if (p.y > 0.03) return;
      const under = underfoot(p);
      const deep = under.z - p.y;
      if (deep < -reach) return;
      const drift = d.vec3f(under.x, 0, under.y);
      keep(arm, deep, up, std.mix(RUB.glass, now.slip, under.w), drift, -1, -velocity.y);
      return;
    }
    const aside = roundRect(p.xz, PHONE_HALF, PHONE.corner);
    if (p.y > -PHONE.thick && aside < 0) {
      // Under the glass already, so out through the phone's side
      const e = d.vec2f(0.002, 0);
      const out = std.normalize(
        d.vec2f(
          roundRect(p.xz + e, PHONE_HALF, PHONE.corner) - aside,
          roundRect(p.xz + e.yx, PHONE_HALF, PHONE.corner) - aside,
        ) + 1e-7,
      );
      const side = d.vec3f(out.x, 0, out.y);
      keep(arm, -aside, side, RUB.glass, d.vec3f(), -1, -std.dot(velocity, side));
      return;
    }
    const deep = FLOOR - p.y;
    if (deep < -reach) return;
    keep(arm, deep, up, RUB.floor, d.vec3f(), -1, -velocity.y);
  };

  const solve = tgpu.computeFn({
    workgroupSize: [COUNT],
    in: { me: d.builtin.localInvocationIndex },
  })(({ me }) => {
    'use gpu';
    const now = moment.$;
    const body = Body(bodies.$[me]);
    const shape = Shape(shapes.$[me]);
    const hovering = now.hover >= 0;
    let velocity = d.vec3f(body.velocity);
    let spin = d.vec3f(body.spin);
    touching.$ = 0;

    if (hovering) {
      // Up first, then across, so what fell off the phone does not come up through it
      const clear = std.smoothstep(-0.12, 0.2, body.position.y);
      const bob = std.sin(now.time * 2.6 + shape.home.x * 7 + shape.home.z * 5) * 0.012;
      const goal = shape.home + d.vec3f(0, now.hover + bob * std.saturate(now.hover * 8), 0);
      const pull = (goal - body.position) * d.vec3f(clear, 1, clear) * HOVER.pull;
      velocity += (std.clamp(pull, d.vec3f(-26), d.vec3f(26)) - velocity * HOVER.damp) * now.dt;
      const shorter = std.select(d.f32(-1), 1, body.turn.w >= 0);
      const righting = body.turn.xyz * (-2 * shorter * HOVER.turn) - spin * HOVER.steady;
      spin += std.clamp(righting, d.vec3f(-160), d.vec3f(160)) * now.dt;
    } else {
      velocity.y -= GRAVITY * now.dt;
    }
    const falling = d.vec3f(velocity);

    if (!hovering) {
      const down = unturned(body.turn, d.vec3f(0, -1, 0));
      for (let k = d.u32(0); k < 8; k++) {
        const arm = turned(body.turn, rimAt(shape, down, k));
        rest(body.position, arm, velocity + std.cross(spin, arm));
      }
      // The lowest point of each of a disc's rims, which it rolls and rattles on
      if (shape.coin > 0) {
        const low = down.xy / std.max(std.length(down.xy), 1e-4);
        for (let k = d.u32(0); k < 2; k++) {
          const face = shape.half.z * (d.f32(k) * 2 - 1);
          const arm = turned(body.turn, d.vec3f(low * shape.corner, face));
          rest(body.position, arm, velocity + std.cross(spin, arm));
        }
      }

      // The phone's edge under a thing that hangs over it, nearest to five places along the thing
      const half = d.vec2f(PHONE_HALF);
      const span = std.length(shape.half);
      if (body.position.y > -0.1 && body.position.y < span) {
        for (let k = -2; k <= 2; k++) {
          const along = turned(body.turn, d.vec3f(d.f32(k) * 0.48 * shape.half.x, 0, 0));
          const spot = body.position.xz + along.xz;
          const inside = roundRect(spot, half, PHONE.corner);
          if (std.abs(inside) > span) continue;
          const e = d.vec2f(0.002, 0);
          const slope = d.vec2f(
            roundRect(spot + e, half, PHONE.corner) - inside,
            roundRect(spot + e.yx, half, PHONE.corner) - inside,
          );
          const out = slope / std.max(std.length(slope), 1e-6);
          const edge = spot - out * (inside + 0.001);
          const under = underfoot(d.vec3f(edge.x, 0, edge.y));
          const arm = d.vec3f(edge.x, under.z, edge.y) - body.position;
          const way = slabOut(unturned(body.turn, arm), shape.half, shape.corner);
          if (way.w > 0.001) continue;
          const normal = turned(body.turn, way.xyz) * -1;
          if (normal.y < 0.15 && std.dot(normal.xz, out) < 0.2) continue;
          const closing = -std.dot(velocity + std.cross(spin, arm), normal);
          const drift = d.vec3f(under.x, 0, under.y);
          const rub = std.mix(RUB.glass, now.slip, under.w);
          keep(arm, -way.w, normal, rub, drift, -1, closing);
        }
      }

      for (let other = d.u32(0); other < COUNT; other++) {
        if (other === me) continue;
        const near = bodies.$[other];
        const theirs = Shape(shapes.$[other]);
        const between = body.position - near.position;
        const reach = span + std.length(theirs.half);
        if (std.dot(between, between) > reach * reach) continue;
        const toThem = std.normalize(between) * -1;
        for (let k = d.u32(0); k < 16; k++) {
          // My rim in their shape, then theirs in mine
          let spot = d.vec3f();
          let normal = d.vec3f();
          let deep = d.f32(0);
          if (k < 8) {
            const low = unturned(body.turn, toThem);
            spot = body.position + turned(body.turn, rimAt(shape, low, k));
            const way = slabOut(
              unturned(near.turn, spot - near.position),
              theirs.half,
              theirs.corner,
            );
            normal = turned(near.turn, way.xyz);
            deep = -way.w;
          } else {
            const low = unturned(near.turn, toThem * -1);
            spot = near.position + turned(near.turn, rimAt(theirs, low, k - 8));
            const way = slabOut(
              unturned(body.turn, spot - body.position),
              shape.half,
              shape.corner,
            );
            normal = turned(body.turn, way.xyz) * -1;
            deep = -way.w;
          }
          if (deep < -0.0005) continue;
          const arm = spot - body.position;
          const theirArm = spot - near.position;
          const meeting =
            velocity + std.cross(spin, arm) - near.velocity - std.cross(near.spin, theirArm);
          keep(arm, deep, normal, RUB.things, theirArm, d.i32(other), -std.dot(meeting, normal));
        }
      }
    }

    speeds.$[me] = d.vec3f(velocity);
    spins.$[me] = d.vec3f(spin);
    std.workgroupBarrier();

    let pushed = d.f32(0);
    let gripped = d.f32(0);
    for (let round = d.u32(0); round < ROUNDS; round++) {
      pushed = 0;
      for (let k = d.u32(0); k < touching.$; k++) {
        const touch = Touch(touches.$[k]);
        let drift = d.vec3f(touch.drift);
        let heft = 1 / shape.mass;
        const bent = turned(
          body.turn,
          unturned(body.turn, std.cross(touch.arm, touch.normal)) * shape.ease,
        );
        heft += std.dot(std.cross(bent, touch.arm), touch.normal);
        let ease = d.f32(1);
        if (touch.other >= 0) {
          const them = d.u32(touch.other);
          const theirs = Shape(shapes.$[them]);
          const turn = d.vec4f(bodies.$[them].turn);
          const bentTheirs = turned(
            turn,
            unturned(turn, std.cross(touch.drift, touch.normal)) * theirs.ease,
          );
          heft += 1 / theirs.mass + std.dot(std.cross(bentTheirs, touch.drift), touch.normal);
          drift = speeds.$[them] + std.cross(spins.$[them], touch.drift);
          ease = 0.5;
        } else {
          gripped = std.max(gripped, std.length(touch.drift));
        }

        const moving = velocity + std.cross(spin, touch.arm) - drift;
        const over = touch.deep - REST.slop;
        const out = std.select(
          touch.deep / now.dt,
          std.min(std.max(over, 0) * REST.rate, REST.fastest),
          touch.deep > 0,
        );
        const wanted = std.max(out, touch.bounce);
        const press = std.max(
          touch.pressed + ((wanted - std.dot(moving, touch.normal)) / heft) * ease,
          0,
        );
        const pressing = touch.normal * (press - touch.pressed);

        const sliding = moving - touch.normal * std.dot(moving, touch.normal);
        let drag = touch.dragged - (sliding / heft) * (0.6 * ease);
        const most = press * touch.rub;
        drag *= std.min(1, most / std.max(std.length(drag), 1e-9));
        const impulse = pressing + drag - touch.dragged;

        velocity += impulse / shape.mass;
        spin += turned(body.turn, unturned(body.turn, std.cross(touch.arm, impulse)) * shape.ease);
        touches.$[k].pressed = press;
        touches.$[k].dragged = d.vec3f(drag);
        if (touch.other < 0) pushed += press;
      }
      std.workgroupBarrier();
      speeds.$[me] = d.vec3f(velocity);
      spins.$[me] = d.vec3f(spin);
      std.workgroupBarrier();
    }

    const grounded = touching.$ > 0;
    if (shape.coin > 0 && !hovering) {
      if (now.twist > 0 && gripped > TWIST.above && spin.y < TWIST.spin && body.upright > 0.8) {
        spin.y += TWIST.rate * now.dt;
        // It is spun about the upright, so what lean the cloth gave it dies down
        spin *= d.vec3f(1, 0, 1) * (1 - std.min(40 * now.dt, 0.5)) + d.vec3f(0, 1, 0);
      }
      // Rolling friction stops a coin that stands still, and hardly slows one that spins
      const still = std.length(spin) < 4 && body.upright > 0.97;
      if (grounded) spin *= 1 - std.min(std.select(d.f32(0.08), 6, still) * now.dt, 0.5);
    } else if (grounded) {
      spin *= 1 - std.min(0.8 * now.dt, 0.5);
    }

    // Turn it, then keep the angular momentum it had, which is what makes a coin wobble
    const momentum = unturned(body.turn, spin) / shape.ease;
    const world = turned(body.turn, momentum);
    const step = d.vec4f(spin * (0.5 * now.dt), 0);
    const q = body.turn;
    let turn = d.vec4f(
      q.xyz + step.xyz * q.w + std.cross(step.xyz, q.xyz),
      q.w - std.dot(step.xyz, q.xyz),
    );
    turn = std.normalize(turn);
    spin = turned(turn, unturned(turn, world) * shape.ease);

    const knock = std.max(std.length(velocity - falling) - GRAVITY * now.dt * 2, 0);
    const axle = turned(turn, d.vec3f(0, 0, 1)).y;
    // A disc stands on any part of its rim
    const stand = std.select(
      turned(turn, d.vec3f(0, 1, 0)).y,
      std.sqrt(std.max(1 - axle * axle, 0)),
      shape.coin > 0,
    );
    // Every thread has read the others by now
    std.storageBarrier();
    bodies.$[me] = Body({
      position: body.position + velocity * now.dt,
      upright: stand,
      turn,
      velocity,
      load: std.mix(body.load, pushed / now.dt, 0.15),
      spin,
      knock: std.max(knock, body.knock * (1 - std.min(3 * now.dt, 1))),
    });
  });
  const solving = root.createComputePipeline({ compute: solve });

  return {
    /** Steps every body once, after the cloth has moved. */
    step(pass: TgpuComputePass) {
      pass.setPipeline(solving);
      pass.dispatchWorkgroups(1);
    },
  };
}
