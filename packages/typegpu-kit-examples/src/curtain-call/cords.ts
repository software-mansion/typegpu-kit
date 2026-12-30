import { cameras, passes } from '@typegpu/kit';
import { d, std, tgpu } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { cordRow, threadAt } from './rig.ts';
import { COLS, HALVES, HEM } from './layout.ts';
import type { Velvet } from './velvet.ts';

/** Segments of a cord, and its radius in world units. */
const SEGMENTS = 40;
const RADIUS = 0.0085;
/** How far from the sill a slack cord starts to bend over it. */
const SOFT = 0.22;
/** Kinds of cord, one of each to a half: from the knob, from the pulley, and up from the pulley. */
const KINDS = 3;

const Cord = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  right: d.vec3f,
  along: d.vec3f,
  across: d.f32,
  length: d.f32,
});

/** The gilt cords: two from the scrubber's knob to the hems, and two that haul the velvet up. */
export function createCords(cloth: Cloth, velvet: Velvet) {
  const now = cloth.now.buffer.as('readonly');
  const { rig } = cloth;

  /** A point `t` of the way along cord `index`. */
  const pointOf = tgpu.fn(
    [d.u32, d.f32],
    d.vec3f,
  )((index, t) => {
    'use gpu';
    const half = index % HALVES;
    const kind = std.intdiv(index, HALVES);
    const side = std.select(d.f32(1), d.f32(-1), half === 0);
    const pulley = d.vec3f(rig.$.pulley.x * side, rig.$.pulley.yz);
    if (kind === 0) {
      const knob = rig.$.knob.xyz;
      // Off its velvet, a cord falls back beside the knob
      const torn = std.select(rig.$.torn.y, rig.$.torn.x, half === 0);
      const hem = std.mix(
        now.$[threadAt(COLS - 1, HEM, half)].xyz,
        d.vec3f(knob.x + 0.3, -rig.$.window.y + 0.02, 0.03),
        std.smoothstep(0, 0.2, torn),
      );
      const long = std.distance(hem, knob);
      const sag = std.mix(0.75, 0.012, rig.$.knob.w) * std.min(long, 1);
      const arc = 4 * t * (1 - t);
      const line = std.mix(knob, hem, t);
      // Slack, it lies along the sill; the knob pulls it taut
      const sill = std.mix(knob.y, -rig.$.window.y + 0.014, std.smoothstep(0, 0.16, t));
      const low = line.y - sag * arc;
      // A smooth maximum, so it bends over the sill without a corner
      const near = std.max(SOFT - std.abs(sill - low), 0) / SOFT;
      const y = std.max(sill, low) + near * near * SOFT * 0.25;
      const lies = std.smoothstep(-SOFT, SOFT, sill - low);
      const at = d.vec3f(line.x, y, line.z + 0.17 * arc * (1 - lies * 0.75));
      // Over the sill it lies on the card, before it goes in through the window
      const over = 1 - std.smoothstep(0, 0.14, at.y + rig.$.window.y);
      return d.vec3f(at.xy, std.max(at.z, std.mix(at.z, 0.03, over)));
    }
    if (kind === 1) {
      const row = d.u32(cordRow(COLS - 1));
      const lead = now.$[threadAt(COLS - 1, row, half)].xyz;
      const arc = 4 * t * (1 - t);
      // Out of sight behind the velvet until it hauls
      const slack = std.saturate(1 - rig.$.hauled.x * 1.6);
      return (
        std.mix(pulley, lead, t) + d.vec3f(0, -0.2 * slack * arc, 0.05 * arc - 0.03 - slack * 0.3)
      );
    }
    const behind = std.saturate(1 - rig.$.hauled.x * 1.6) * 0.3;
    return pulley + d.vec3f(0, t * (rig.$.window.y + 0.1 - pulley.y), 0.02 - behind);
  });

  return passes.drawing({
    label: 'cords',
    draw: (pass) => pass.draw(SEGMENTS * 6, KINDS * HALVES),
    Vertex: Cord,
    at: (vertex, instance) => {
      'use gpu';
      const corner = vertex % 6;
      const across = std.select(d.f32(-1), d.f32(1), corner === 1 || corner === 2 || corner === 4);
      const low = std.select(d.u32(0), d.u32(1), corner >= 2 && corner !== 3);
      const t = d.f32(std.intdiv(vertex, 6) + low) / SEGMENTS;
      const here = pointOf(instance, t);
      const along = std.normalize(pointOf(instance, t + 0.02) - pointOf(instance, t - 0.02));
      const eye = std.normalize(cameras.current.$.position - here);
      const right = std.normalize(std.cross(along, eye));
      // The hauling cords are out of sight until they pull
      const shown = std.select(
        std.smoothstep(0.3, 0.6, rig.$.hauled.x),
        d.f32(1),
        instance < HALVES,
      );
      const world = here + right * (across * RADIUS * shown);
      return Cord({
        position: cameras.toClip(world),
        world,
        normal: eye,
        right,
        along,
        across,
        length: t * std.distance(pointOf(instance, 0), pointOf(instance, 1)),
      });
    },
    pixelOf: ({ world, normal, right, along, across, length }) => {
      'use gpu';
      const round = std.sqrt(std.max(1 - across * across, 0));
      const twist = std.sin(length * 260 + across * 1.7);
      const face = std.normalize(
        normal * round + right * (across + twist * 0.3) + along * (twist * 0.3),
      );
      const shade = std.mix(0.5, 1.15, round) * std.mix(0.6, 1.1, twist * 0.5 + 0.5);
      return d.vec4f(
        velvet.gold(world, face, std.normalize(along + right * 0.5), d.f32(1)) * shade,
        1,
      );
    },
  });
}
