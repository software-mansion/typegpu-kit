// The sun: where it hangs, how it swings by itself, follows a finger and drops back into its ring

import { cameras, clock, passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Box } from './layout.ts';
import type { Look } from './light.ts';
import type { Vec3 } from './stones.ts';

/** Radius of the sun and of its ring, and the width of the ring's line, in world units. */
const DISC = 0.27;
const RING = 0.38;
const LINE = 0.016;
/** How near home a finger must come for the ring to take the sun, in world units. */
const PULL = 0.42;
/** The sun swings as a clock's pendulum does: this is its pivot from home. */
const PIVOT = [2.6, 3.3] as const;
/** How near home the sun counts as in its ring. */
const HOME = 0.012;

const Places = d.struct({ sun: d.vec3f, away: d.f32, home: d.vec3f });
const Vertex = d.struct({ position: d.vec4f, at: d.vec2f, ring: d.f32 });

export function createSun(
  root: TgpuRoot,
  look: { readonly $: d.Infer<typeof Look> },
  onHome: () => void,
) {
  const places = root.createUniform(Places);
  let home: Vec3 = [0, 0, 1];
  let box: Box = { left: 0, right: 0, low: 0, high: 0 };
  const target = [0, 0, 0];
  const spring = clock.spring({ value: [0, 0, 0], stiffness: 340, damping: 29 });
  const position = [0, 0, 0] as [number, number, number];
  let resting = false;

  const drawing = passes.drawing({
    label: 'sun',
    Vertex,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const at = d.vec2f(d.f32(vertexIndex & 1), d.f32(vertexIndex >>> 1)) * 2 - 1;
      const size = RING + LINE * 3;
      const middle = std.select(places.$.sun, places.$.home, instanceIndex === 0);
      const eye = cameras.current.$;
      return Vertex({
        position: cameras.toClip(middle + (eye.right * at.x + eye.up * at.y) * size),
        at: at * size,
        ring: std.select(d.f32(0), 1, instanceIndex === 0),
      });
    },
    pixelOf: ({ at, ring }) => {
      'use gpu';
      const far = std.length(at);
      const soft = std.fwidth(far);
      const disc = std.saturate((DISC - far) / soft + 0.5);
      const circle = std.saturate((LINE - std.abs(far - RING)) / soft + 0.5) * places.$.away;
      const color = std.select(look.$.accent, look.$.ink, ring > 0.5);
      return d.vec4f(color, std.select(disc, circle, ring > 0.5));
    },
    blend: {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    },
    primitive: { topology: 'triangle-strip' },
    draw: (pass) => pass.draw(4, 2),
  });

  return {
    drawing,
    /** Where the sun is now. */
    position: position as Vec3,

    /** Hangs the ring at `place`, and lets the sun go no farther than `limits`. */
    hang(place: Vec3, limits: Box) {
      home = place;
      box = limits;
      target.splice(0, 3, ...place);
      place.forEach((value, k) => (spring.value[k] = value));
      spring.velocity.fill(0);
      resting = true;
    },

    /** Swings the sun `turn` radians along its arc from home. */
    swing(turn: number) {
      const angle = Math.atan2(-PIVOT[1], -PIVOT[0]) + turn;
      const radius = Math.hypot(...PIVOT);
      target[0] = home[0] + PIVOT[0] + Math.cos(angle) * radius;
      target[1] = home[1] + PIVOT[1] + Math.sin(angle) * radius;
      if (turn === 0) target.splice(0, 3, ...home);
    },

    /** Leads the sun to a point in its plane, or into the ring when close. */
    lead(x: number, y: number) {
      target[0] = Math.min(Math.max(x, box.left), box.right);
      target[1] = Math.min(Math.max(y, box.low), box.high);
      if (Math.hypot(target[0] - home[0], target[1] - home[1]) < PULL) {
        target.splice(0, 3, ...home);
      }
    },

    /** Whether a ray meets the sun, or its ring. */
    hit({ origin, direction }: cameras.CpuRay<ArrayLike<number>>) {
      const o = position.map((value, k) => value - origin[k]!);
      const along = o.reduce((sum, value, k) => sum + value * direction[k]!, 0);
      return o.reduce((sum, value) => sum + value * value, 0) - along * along < RING * RING;
    },

    update(dt: number) {
      const { value, velocity } = spring;
      spring.step(target, dt);
      const goingHome = target[0] === home[0] && target[1] === home[1];
      const off = Math.hypot(value[0]! - home[0], value[1]! - home[1]);
      const speed = Math.hypot(velocity[0]!, velocity[1]!);
      const arrived = goingHome && off < HOME && speed < 0.4;
      // At rest it is exactly home, so the shadow is exactly the time
      if (arrived) for (let k = 0; k < 3; k++) value[k] = home[k]!;
      if (arrived && !resting) onHome();
      resting = arrived;
      for (let k = 0; k < 3; k++) position[k] = value[k]!;
      places.write({
        sun: d.vec3f(...position),
        away: Math.min(off / 0.3, 1),
        home: d.vec3f(...home),
      });
    },
  };
}
