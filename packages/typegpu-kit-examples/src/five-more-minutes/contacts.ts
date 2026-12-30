import { grid, rows } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { ACROSS, ALONG, LAYER, PARTICLES } from './layout.ts';

/** Metres two surfaces of the duvet keep apart, and how deep one still finds its way out. */
const GAP = 0.016;
const DEEPEST = 0.055;
/** Metres along a surface that one of its points covers. */
const WIDE = 0.036;
/** Particles along the fabric nearer than this never collide: the filling holds them apart. */
const NEAR = 7;
/** The most one step pushes a particle, in metres. */
const MOST = 0.008;
/**
 * Contacts add up in whole steps of this fraction, since a grid lists neighbours in any order and a
 * sum of floats would depend on it.
 */
const FINE = 2 ** 20;

/** A point of the duvet's surface, as the ones round it see it. */
const Touch = d.struct({
  at: d.vec3f,
  /** Its row, column and layer, in ten bits each. */
  place: d.u32,
  /** Unit normal out of the filling. */
  out: d.vec3f,
});

const isParticle = (index: number) => {
  'use gpu';
  return index < PARTICLES;
};

/** Whether a particle is the one in four that the grid sorts. */
const isSorted = (index: number) => {
  'use gpu';
  const flat = index % LAYER;
  return isParticle(index) && (((flat % ACROSS) | std.intdiv(flat, ACROSS)) & 1) === 0;
};

/**
 * Keeps the duvet from passing through itself. A grid sorts one particle in four by place once a
 * step, and each particle is pushed out of the surfaces that face it.
 */
export function createContacts(root: TgpuRoot, points: { readonly $: d.v4f[] }) {
  const push = root.createBuffer(d.arrayOf(d.vec3f, PARTICLES)).$usage('storage');
  const pushOut = push.as('mutable');

  const touchAt = (index: number) => {
    'use gpu';
    const layer = std.intdiv(index, LAYER);
    const flat = index % LAYER;
    const x = flat % ACROSS;
    const y = std.intdiv(flat, ACROSS);
    const base = layer * LAYER;
    const up = std.select(y, y - 1, y > 0);
    const left = std.select(x, x - 1, x > 0);
    const across =
      points.$[base + y * ACROSS + std.min(x + 1, ACROSS - 1)].xyz -
      points.$[base + y * ACROSS + left].xyz;
    const down =
      points.$[base + std.min(y + 1, ALONG - 1) * ACROSS + x].xyz -
      points.$[base + up * ACROSS + x].xyz;
    const raw = std.cross(down, across) * std.select(d.f32(-1), d.f32(1), layer === 0);
    return Touch({
      at: points.$[index].xyz,
      place: x | (y << 10) | (layer << 20),
      out: raw / std.max(std.length(raw), 1e-9),
    });
  };

  const cells = grid.create(
    root,
    {
      capacity: PARTICLES,
      alive: isSorted,
    },
    {
      low: d.vec3f(-2, -0.62, -1.6),
      size: d.vec3f(4, 2.4, 5),
      sight: Math.hypot(DEEPEST, WIDE),
      item: Touch,
      position: (index) => {
        'use gpu';
        return d.vec3f(points.$[index].xyz);
      },
      itemOf: touchAt,
    },
  );

  const pushing = rows.each(
    root,
    { capacity: PARTICLES, alive: isParticle },
    (index) => {
      'use gpu';
      const me = touchAt(index);
      const x = d.i32(me.place & 1023);
      const y = d.i32((me.place >>> 10) & 1023);
      let sum = d.vec3i();
      let seen = d.i32(0);
      const near = d.ref(cells.around(me.at));
      while (cells.next(near)) {
        const other = cells.neighbour(near);
        const aside = std.max(
          std.abs(d.i32(other.place & 1023) - x),
          std.abs(d.i32((other.place >>> 10) & 1023) - y),
        );
        if (aside < NEAR || std.dot(me.out, other.out) > 0) continue;
        const off = me.at - other.at;
        const high = std.dot(off, other.out);
        const wide = std.length(off - other.out * high);
        if (high > GAP || high < -DEEPEST || wide > WIDE) continue;
        const weight = 1 - wide / WIDE;
        sum += d.vec3i(other.out * ((GAP - high) * weight * FINE));
        seen += d.i32(weight * FINE);
      }
      // The surface it meets moves the other half of the way
      const way = d.vec3f(sum) * (0.5 / std.max(d.f32(seen), 0.4 * FINE));
      pushOut.$[index] = way * std.min(1, MOST / std.max(std.length(way), 1e-9));
    },
    { label: 'self-contact' },
  );

  return {
    /** Metres each particle moves over the next step to leave the surfaces it is in. */
    push: push.as('readonly'),

    /** Finds the contacts, before a step. */
    prepare(pass: TgpuComputePass) {
      cells.sort(pass);
      pushing.dispatch(pass);
    },
  };
}
