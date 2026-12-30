import { d, std, type TgpuRoot } from 'typegpu';
import { resist } from './fabric.ts';
import { BED, Body, DISC, FLOOR, LIMBS } from './layout.ts';

/** Metres a layer keeps from what it lies on. */
const SKIN = 0.012;
/** Coulomb friction against the sleeper and the sheet. */
const FRICTION = { body: 0.5, bed: 0.32 };

const Tick = d.struct({ done: d.u32 });

/** What the duvet lands on: the sleeper as it moves, the mattress and the floor. */
export function createLanding(root: TgpuRoot) {
  /** The sleeper at the last frame and at this one. */
  const bodies = root.createUniform(d.arrayOf(Body, 2));
  /** Substeps in this frame, and how many of them are done. */
  const steps = root.createUniform(d.f32, 1);
  const tick = root.createMutable(Tick);

  /** Keeps a particle that was at `before` out of everything, with friction, or `through` the sleeper. */
  const land = (at: d.v3f, before: d.v3f, through: boolean) => {
    'use gpu';
    let p = d.vec3f(at);
    // What the sleeper's body did since the last frame, one substep of it
    const whole = steps.$;
    const share = std.saturate(d.f32(tick.$.done) / whole);
    const middle = std.mix(bodies.$[0].middle, bodies.$[1].middle, share);
    const axis = std.normalize(std.mix(bodies.$[0].axis.xyz, bodies.$[1].axis.xyz, share));
    const drift = (bodies.$[1].middle.xyz - bodies.$[0].middle.xyz) / whole;

    const off = p - middle.xyz;
    const high = std.dot(off, axis);
    const flat = off - axis * high;
    const wide = std.max(std.length(flat), 1e-6);
    const out = flat / wide;
    const sign = std.select(d.f32(-1), d.f32(1), high >= 0);
    const corner = d.vec2f(
      wide - DISC.radius - middle.w + DISC.rounding,
      std.abs(high) - DISC.half - middle.w + DISC.rounding,
    );
    const rim = std.max(corner, d.vec2f());
    const near = std.length(rim) + std.min(std.max(corner.x, corner.y), 0) - DISC.rounding - SKIN;
    if (near < 0 && !through) {
      let normal = axis * sign;
      if (corner.x > 0 && corner.y > 0) {
        normal = std.normalize(out * rim.x + axis * (sign * rim.y));
      } else if (corner.x > corner.y) {
        normal = d.vec3f(out);
      }
      p = resist(p, before, normal, -near, drift, FRICTION.body);
    }

    for (const l of std.range(LIMBS)) {
      const was = bodies.$[0].limbs[l];
      const will = bodies.$[1].limbs[l];
      const a = std.mix(was.a, will.a, share);
      const b = std.mix(was.b, will.b, share);
      const bone = b.xyz - a.xyz;
      const t = std.saturate(std.dot(p - a.xyz, bone) / std.max(std.dot(bone, bone), 1e-8));
      const spot = std.mix(a, b, t);
      const way = p - spot.xyz;
      const far = std.max(std.length(way), 1e-6);
      const deep = spot.w + SKIN - far;
      if (deep > 0 && !through) {
        const carried = std.mix(will.a.xyz - was.a.xyz, will.b.xyz - was.b.xyz, t) / whole;
        p = resist(p, before, way / far, deep, carried, FRICTION.body);
      }
    }

    // The mattress, a rounded box, and the floor
    const box = p - BED.middle;
    const q = std.abs(box) - BED.half + BED.rounding;
    const edge = std.max(q, d.vec3f());
    const from = std.length(edge) + std.min(std.max(q.x, std.max(q.y, q.z)), 0) - BED.rounding;
    if (from < SKIN) {
      let normal = d.vec3f(0, 1, 0);
      if (std.dot(edge, edge) > 1e-9) {
        normal = std.normalize(edge * std.sign(box));
      }
      p = resist(p, before, normal, SKIN - from, d.vec3f(), FRICTION.bed);
    }
    if (p.y < FLOOR + SKIN) {
      p = resist(p, before, d.vec3f(0, 1, 0), FLOOR + SKIN - p.y, d.vec3f(), FRICTION.bed);
    }
    return p;
  };

  return { bodies, steps, tick, land };
}
