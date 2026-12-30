// The balls: heavy spheres the fabrics throw, steered on each launch to land where they were told

import { randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { PARTS } from './cloth.ts';
import { HEIGHT, KEYS, RING } from './layout.ts';
import { BALLS, Ball, GO, HOPS, STEP, type State } from './state.ts';

/** Every ball's radius. */
export const RADIUS = 0.42;
/** Seconds in the air before a touch counts as a landing. */
const FLIGHT = 0.07;
/** How fast a held ball follows the finger, per second. */
const FOLLOW = 26;
/** The shortest hop, in seconds. */
const SHORTEST = 0.3;
/** Launch speeds a flung ball keeps between, squared over twice gravity: the height of a hop. */
const APEX = { low: 1.05, high: 4.6, boost: 1.3 };
/** The height at which the fabric has thrown a rising ball as far as it will. */
const LEAVES = -0.05;
/** How much speed the hard parts and other balls give back. */
const BOUNCE = 0.45;
/** Seconds a fabric has to throw a ball that is due elsewhere, before it leaves by itself. */
const LATE = 0.46;
/** Below this speed a landing is just settling. */
const TIRED = 3.2;
/** Where a ball waits while it is away. */
const NOWHERE = d.vec3f(0, -40, 0);
/** The `goal` of a ball that leaves for good, and of one that has left. */
const GONE = -2;
const LEFT = -3;

export function createBalls(root: TgpuRoot, state: State) {
  const { balls, orders, places, world, near, pushes, ticks } = state;

  /** The key nearest to `spot` on the deck, leaving out `but`. */
  const nearest = (spot: d.v2f, but: number) => {
    'use gpu';
    let best = d.i32(0);
    let least = d.f32(1e9);
    for (let key = 0; key < KEYS; key++) {
      const at = places.$[key].at;
      const away = std.distance(spot, at.xz) - at.w;
      if (key !== but && away < least) {
        least = away;
        best = key;
      }
    }
    return best;
  };

  /** Sends a ball to `target` in `seconds`, turning a somersault on longer flights. */
  const send = (ball: d.ref<d.Infer<typeof Ball>>, target: d.v3f, seconds: number) => {
    'use gpu';
    const way = target - ball.$.position;
    const g = world.$.gravity;
    ball.$.velocity = d.vec3f(way.x, way.y + 0.5 * g * seconds * seconds, way.z) / seconds;
    const level = d.vec3f(way.z, 0, -way.x);
    const flat = std.length(level);
    if (seconds > 0.45 && flat > 0.4) {
      ball.$.flip = d.vec4f(level / flat, seconds);
    } else {
      ball.$.flip = d.vec4f(1, 0, 0, 0);
    }
    ball.$.riding = 0;
    ball.$.air = 0;
    ball.$.due = d.f32(ticks.$) + seconds / STEP;
  };

  /** What `ball` does as it leaves the fabric of `key`, once the fabric throws it. */
  const launch = (ball: d.ref<d.Infer<typeof Ball>>, index: number) => {
    'use gpu';
    const order = orders.$[index].next[ball.$.landings % HOPS];
    const known = order.w === d.f32(ball.$.landings);
    const go = std.select(GO.free, d.i32(order.x), known);
    const key = d.i32(order.y);
    if (go === GO.stay) {
      return;
    }
    if (go === GO.away) {
      // Past the viewer's ears, every ball a little to its own side of the lens
      const middle = places.$[8].at.xz + d.vec2f(-0.35, 0.6);
      const aside = (ball.$.position.xz - middle) * 0.8;
      const way = world.$.viewer.xyz + d.vec3f(aside.x, 0, aside.y) - ball.$.position;
      ball.$.velocity = std.normalize(way) * 33;
      ball.$.flip = d.vec4f(1, 0, 0, 0);
      ball.$.goal = GONE;
      ball.$.due = 0;
      ball.$.riding = 0;
      ball.$.air = 0;
      return;
    }
    if (go === GO.key) {
      const at = places.$[key].at;
      const seconds = std.max((order.z - d.f32(ticks.$)) * STEP, SHORTEST);
      ball.$.goal = key;
      send(ball, at.xyz + d.vec3f(0, ball.$.radius, 0), seconds);
      // With its eyes on somebody it keeps its face to them
      if (orders.$[index].gaze.w > 0.5) {
        ball.$.flip = d.vec4f(1, 0, 0, 0);
      }
      return;
    }

    // A flung ball: the fabric chooses the way, and it is helped to the key that lies there
    const left = 1 - d.f32(ball.$.hops) / std.max(world.$.hops, 1);
    const speed = ball.$.velocity.y;
    if (left <= 0 || (speed < TIRED && ball.$.hops > 0)) {
      ball.$.goal = ball.$.key;
      return;
    }
    const g = world.$.gravity;
    const lowest = std.mix(APEX.low, APEX.low * 2, left);
    const up = std.clamp(
      speed * APEX.boost,
      std.sqrt(2 * g * lowest),
      std.sqrt(2 * std.max(g, 14) * APEX.high),
    );
    const seconds = (2 * up) / g;
    let way = ball.$.velocity.xz * std.min(seconds, 1.2) * 1.4;
    if (std.length(way) < 1.1) {
      const angle = randf.sample() * 2 * Math.PI;
      way = d.vec2f(std.cos(angle), std.sin(angle)) * 2.6;
    }
    const key2 = nearest(ball.$.position.xz + way, ball.$.key);
    const at = places.$[key2].at;
    const off = d.vec3f(randf.sample() - 0.5, 0, randf.sample() - 0.5) * (0.35 * at.w);
    ball.$.goal = key2;
    ball.$.hops += 1;
    send(ball, at.xyz + off + d.vec3f(0, ball.$.radius, 0), seconds);
  };

  /** Keeps a ball off the rings, the deck, the floors under the fabrics and the table. */
  const collide = (ball: d.ref<d.Infer<typeof Ball>>, deck: d.v4f) => {
    'use gpu';
    const r = ball.$.radius;
    const p = d.vec3f(ball.$.position);
    let open = false;
    for (let key = 0; key < KEYS; key++) {
      const at = places.$[key].at;
      const out = p.xz - at.xz;
      const far = std.length(out);
      const middle = RING.middle * at.w;
      const tube = RING.tube * std.sqrt(at.w);
      if (far < middle) {
        open = true;
      }
      if (std.abs(far - middle) < r + tube && std.abs(p.y) < r + tube) {
        const spot = out * (middle / std.max(far, 1e-4));
        const from = p - d.vec3f(at.x + spot.x, 0, at.z + spot.y);
        const deep = std.length(from) - r - tube;
        if (deep < 0 && ball.$.riding === 0 && ball.$.velocity.y < 0) {
          const normal = std.normalize(from);
          const into = std.dot(ball.$.velocity, normal);
          ball.$.position -= normal * deep;
          ball.$.velocity -= normal * (std.min(into, 0) * (1 + BOUNCE));
        }
      }
    }
    if (open) {
      if (ball.$.position.y < HEIGHT.floor + r) {
        ball.$.position.y = HEIGHT.floor + r;
        ball.$.velocity.y = std.max(ball.$.velocity.y, 0);
      }
      return;
    }
    const over = std.abs(p.xz - deck.xy) - deck.zw * 0.5;
    const ground = std.select(HEIGHT.table, HEIGHT.deck, std.max(over.x, over.y) < 0);
    if (p.y < ground + r) {
      // It missed every key, so it hops to the nearest one
      ball.$.position.y = ground + r;
      const key = nearest(p.xz, -1);
      const at = places.$[key].at;
      const g = std.max(world.$.gravity, 14);
      const seconds = std.sqrt((8 * (1.3 - ground)) / g);
      ball.$.goal = key;
      ball.$.squashing += 3;
      send(ball, at.xyz + d.vec3f(0, r, 0), seconds);
    }
  };

  const deck = root.createUniform(d.vec4f);

  /** Moves every ball one step, in turn, so that pairs of them meet without a race. */
  const roll = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    randf.seed2(d.vec2f(d.f32(ticks.$ % 9973) / 9973, 0.37));
    const g = world.$.gravity;
    for (let i = 0; i < KEYS; i++) {
      near.$[i] = 0;
    }
    for (let i = 0; i < BALLS; i++) {
      const order = orders.$[i];
      const ball = Ball(balls.$[i]);
      const push =
        d.vec3f(
          d.f32(std.atomicExchange(pushes.$[i * 4], 0)),
          d.f32(std.atomicExchange(pushes.$[i * 4 + 1], 0)),
          d.f32(std.atomicExchange(pushes.$[i * 4 + 2], 0)),
        ) / PARTS;
      if (ball.stamp !== order.stamp) {
        ball.stamp = order.stamp;
        ball.position = d.vec3f(order.position);
        ball.velocity = d.vec3f(order.velocity);
        ball.landings = 0;
        ball.hops = 0;
        ball.key = -1;
        ball.goal = -1;
        ball.riding = 0;
        ball.air = 1;
        ball.size = 0;
        ball.squash = 0;
        ball.squashing = 0;
        ball.due = 0;
        ball.flip = d.vec4f(1, 0, 0, 0);
        ball.gaze = order.position + d.vec3f(0, 0, 20);
      }
      ball.radius = RADIUS;
      if (ball.goal === GONE && ball.position.y > world.$.viewer.y + 1.5) {
        ball.goal = LEFT;
      }
      if (order.live < 0.5 || ball.goal === LEFT) {
        ball.size = 0;
        ball.position = d.vec3f(NOWHERE);
        ball.velocity = d.vec3f();
        balls.$[i] = Ball(ball);
        continue;
      }
      ball.size += (1 - ball.size) * (1 - std.exp(-STEP * 22));

      const held = order.hold.w > 0.5;
      const pushed = std.length(push);
      let press = d.f32(0);
      if (held) {
        const step = (order.hold.xyz - ball.position) * (1 - std.exp(-STEP * FOLLOW));
        const most = 20 * STEP;
        ball.velocity = step * (std.min(1, most / std.max(std.length(step), 1e-6)) / STEP);
        ball.riding = 1;
        ball.air = 0;
        ball.hops = 0;
        ball.due = d.f32(ticks.$);
        ball.key = nearest(ball.position.xz, -1);
        ball.goal = ball.key;
        press = std.saturate(-ball.position.y) * 0.16;
      } else {
        ball.velocity += push;
        // One that leaves for good flies on, past the viewer
        ball.velocity.y -= std.select(g, 0, ball.goal === GONE) * STEP;
        const left = (ball.due - d.f32(ticks.$)) * STEP;
        if (ball.riding === 0 && ball.goal >= 0 && left > 0.08) {
          // Knocked off its way, it still finds its key in time
          const at = places.$[ball.goal].at;
          const way = at.xyz + d.vec3f(0, ball.radius, 0) - ball.position;
          const need = d.vec3f(way.x, way.y + 0.5 * g * left * left, way.z) / left;
          const off = std.max(std.length(need - ball.velocity) - 0.8, 0);
          ball.velocity += (need - ball.velocity) * std.min(off, 1) * (1 - std.exp(-STEP * 12));
        }
      }
      ball.position += ball.velocity * STEP;

      ball.air += STEP;
      if (pushed > 1e-4) {
        const falling = -ball.velocity.y;
        // A fabric may still push a ball it has just thrown, which is no landing
        if (ball.riding === 0 && ball.air > FLIGHT && falling > -1) {
          ball.landings += 1;
          ball.riding = 1;
          ball.key = nearest(ball.position.xz, -1);
          ball.impact = std.max(falling, 0);
          ball.squashing += std.min(std.max(falling, 0) * 0.22, 3);
          ball.flip = d.vec4f(1, 0, 0, 0);
          // The fabric grips one that knows its next hop, or a long flight would carry it off
          if (order.next[ball.landings % HOPS].w === d.f32(ball.landings)) {
            ball.velocity *= d.vec3f(0.25, 1, 0.25);
          }
        }
        if (ball.riding === 1) {
          ball.air = 0;
        }
      }
      if (ball.riding === 1 && !held) {
        const at = places.$[std.max(ball.key, 0)].at;
        const next = order.next[ball.landings % HOPS];
        if (next.w === d.f32(ball.landings) && d.i32(next.x) === GO.stay) {
          ball.velocity *= std.exp(-STEP * d.vec3f(9, 7, 9));
          ball.velocity += (at.xyz - ball.position) * d.vec3f(26 * STEP, 0, 26 * STEP);
        }
        const due = next.w === d.f32(ball.landings) && d.i32(next.x) === GO.key;
        const late = due && (d.f32(ticks.$) - ball.due) * STEP > LATE;
        if ((ball.velocity.y > 0.6 && ball.position.y > LEAVES) || late) {
          launch(d.ref(ball), i);
        }
        if (ball.riding === 1) {
          // A tired ball rolls to the middle, where the fabric sags the most
          ball.velocity.x += (at.x - ball.position.x) * 9 * STEP;
          ball.velocity.z += (at.z - ball.position.z) * 9 * STEP;
          ball.velocity *= std.exp(-STEP * 0.7);
        }
      }

      for (let j = 0; j < i; j++) {
        const other = Ball(balls.$[j]);
        if (ball.goal === GONE || other.goal === GONE) continue;
        const from = ball.position - other.position;
        const deep = ball.radius * ball.size + other.radius * other.size - std.length(from);
        if (deep > 0 && other.size > 0.2) {
          const normal = std.normalize(from + d.vec3f(1e-4, 0, 0));
          const into = std.dot(ball.velocity - other.velocity, normal);
          const swapped = normal * (std.min(into, 0) * -(1 + BOUNCE) * 0.5);
          const otherHeld = orders.$[j].hold.w > 0.5;
          if (!held) {
            ball.position += normal * (deep * 0.5);
            ball.velocity += swapped;
          }
          if (!otherHeld) {
            balls.$[j].position -= normal * (deep * 0.5);
            balls.$[j].velocity -= swapped;
          }
        }
      }
      collide(d.ref(ball), deck.$);
      ball.velocity *= std.min(1, 34 / std.max(std.length(ball.velocity), 1e-3));

      // What shows: the dent of an impact springs back, and the eyes find where it is going
      ball.squashing += ((press - ball.squash) * 900 - ball.squashing * 26) * STEP;
      ball.squash = std.clamp(ball.squash + ball.squashing * STEP, -0.18, 0.3);
      let look = d.vec3f(world.$.viewer.xyz);
      if (order.gaze.w > 0.5) {
        look = d.vec3f(order.gaze.xyz);
      } else if (ball.goal >= 0 && ball.riding === 0) {
        look = d.vec3f(places.$[ball.goal].at.xyz);
      }
      const quick = std.select(d.f32(14), 45, order.gaze.w > 0.5);
      ball.gaze += (look - ball.gaze) * (1 - std.exp(-STEP * quick));
      const startled = order.gaze.w > 1.5 || (ball.riding === 0 && order.gaze.w > 0.5);
      const flown = std.select(d.f32(0), 0.5, startled);
      const wide = 1 + std.max(std.saturate(-ball.position.y - 0.1) * 0.55, flown);
      ball.wide += (wide - ball.wide) * (1 - std.exp(-STEP * 18));

      for (let key = 0; key < KEYS; key++) {
        const at = places.$[key].at;
        const reach = at.w + ball.radius;
        if (std.distance(at.xz, ball.position.xz) < reach && ball.position.y < ball.radius + 0.6) {
          near.$[key] = near.$[key] | (d.u32(1) << d.u32(i));
        }
      }
      balls.$[i] = Ball(ball);
    }
    ticks.$ += 1;
  });

  const rolling = root.createComputePipeline({ compute: roll });
  return {
    deck,
    step(pass: TgpuComputePass) {
      pass.setPipeline(rolling);
      pass.dispatchWorkgroups(1);
    },
  };
}

export type Balls = ReturnType<typeof createBalls>;
