import { grid, lists, rows } from '@typegpu/kit';
import { randf } from '@typegpu/noise';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { Dot, formTone, Look, measure, paperTone, turned, unturned } from './dots.ts';
import { distanceTo, outward } from './form.ts';

/** Seconds a simulation step. */
export const STEP = 1 / 120;
/** The largest bead's diameter, which is the neighbour grid's cell. */
const CELL = 0.052;
/** Beads differ in size by this part either way. */
const VARIED = 0.2;
export const BIGGEST = CELL / 2 / (1 + VARIED);
/** The box in which beads push each other: the paper around the form, as high as a heap gets. */
const HEAP = { low: d.vec3f(-3.2, 0, -2.8), size: d.vec3f(6.4, 0.72, 5.6) };

const GRAVITY = 9;
/** Speed a bead keeps when it bounces off the paper and off the form. */
const BOUNCE = { paper: 0.42, form: 0.3 };
/** Impacts slower than this don't bounce, in world units a second. */
const SOFT = 0.35;
/** World units a second at which a tap's shock runs over the form. */
const SHOCK = 3.4;
/** World units a second at which beads climb. */
const CLIMB = 2.1;
/** Seconds after which a climbing bead is drawn straight to its place. */
const LATE = 1.5;
/** The area of dots that covers a place in solid ink, overlaps included. */
const DARKEST = 1.7;
/** Seconds the eyes stay after a tap, with nothing around them. */
export const STARE = 1.95;
/** Seconds between one eye's drop and the other's. */
const WINK = 0.16;
/** The part of the beads under a tap that stay, and the pace at which the others burst off. */
const BURST = { from: 0.6, pace: 2.6 };
/** The height on the form where its ears begin. */
const EARS = 1.62;
/** The height of its chin, and the part of the beads above it that roll about, at what pace. */
const HEAD = 0.98;
const ROLLING = { face: 0.03, ears: 0.24 };
const ROLL = 0.11;

const GOLDEN = 0.618034;
/** The part of the beads that cling to the form and run down it, and how slowly. */
const CLINGING = { part: 0.5, drag: 7 };

/** What a bead does, in `state`. */
const PRINTED = 0;
const LOOSE = 1;
/** Fell away without ink: nothing to see until the others are back. */
const BLANK = 2;

const Bead = d.struct({
  position: d.vec3f,
  /** World units. */
  radius: d.f32,
  velocity: d.vec3f,
  /** From a printed dot at 0 to a round bead at 1. */
  round: d.f32,
  /**
   * When a printed dot swells into a bead, or 0 for one that nobody touched. For a loose one, when
   * it drops.
   */
  release: d.f32,
  /** When it starts back to its place. */
  wake: d.f32,
  /** The radius that its place asks for now. */
  print: d.f32,
  state: d.u32,
});

/** What the pointer does in a frame. */
export const Touch = d.struct({
  /** A stroke's ends, or a tap twice. */
  start: d.vec3f,
  kind: d.u32,
  end: d.vec3f,
  reach: d.f32,
  /** The way beads are thrown, in world units a second. */
  push: d.vec3f,
  /** The pace at which it throws them outwards. */
  blow: d.f32,
  /** Seconds before the beads it loosens start back. */
  hold: d.f32,
});
export const NOTHING = 0;
/** Everything falls, from the touch outwards. */
export const SPILL = 1;
/** Only what the stroke covers falls. */
export const RUB = 2;

const Seen = d.struct({ position: d.vec3f, radius: d.f32, velocity: d.vec3f });

export interface Options {
  /** Places from `points.spread`. */
  readonly places: Float32Array;
  readonly look: { readonly $: Look };
  readonly touch: { readonly $: d.Infer<typeof Touch> };
  /** Counts a bead that struck the paper. */
  readonly struck: () => void;
  /** Counts a bead that is back in its place. */
  readonly placed: () => void;
}

/**
 * The ink: a row for each dot, which is printed on the form, falls and rolls as a bead, and climbs
 * back. The drawing reads the same row in all three, so a dot lets go exactly where it was drawn.
 */
export function createBeads(root: TgpuRoot, { places, look, touch, struck, placed }: Options) {
  const capacity = places.length / 4;
  const dots = root.createBuffer(d.arrayOf(Dot, capacity)).$usage('storage');
  const state = root.createBuffer(d.arrayOf(Bead, capacity)).$usage('storage');
  const dotsIn = dots.as('readonly');
  const dotsOut = dots.as('mutable');
  const beads = state.as('mutable');
  const beadsIn = state.as('readonly');

  const all: rows.Live = { capacity };
  const shown = lists.create(root, all, { draws: [{ vertexCount: 4 }], label: 'shown' });
  const adrift = lists.create(root, all, { label: 'adrift' });
  const loose = adrift.groups[0];

  /** Where dot `i` belongs now. */
  const homeOf = (i: number) => {
    'use gpu';
    const dot = dotsIn.$[i];
    if (dot.paper === 1) {
      return d.vec3f(dot.home);
    }
    return turned(dot.home, look.$.turn);
  };
  const normalOf = (i: number) => {
    'use gpu';
    const dot = dotsIn.$[i];
    if (dot.paper === 1) {
      return d.vec3f(dot.normal);
    }
    return turned(dot.normal, look.$.turn);
  };

  /** The radius a dot is printed at, 0 while its place is too light for its rank. */
  const printed = (i: number, home: d.v3f, normal: d.v3f) => {
    'use gpu';
    const dot = Dot(dotsIn.$[i]);
    const settings = Look(look.$);
    const size = settings.dot * settings.pixel * std.distance(home, settings.eye);
    const room = 1 / (Math.PI * size * size * settings.density);
    if (dot.rank > DARKEST * room) {
      return 0;
    }
    let ink = d.f32(0);
    if (dot.paper === 1) {
      ink = paperTone(settings, home);
    } else {
      ink = formTone(settings, dot, home, normal);
    }
    if (ink < 0.012) {
      return 0;
    }
    // Dots overlap more the closer they get, so covering most of the paper takes more than its area
    const cover = ink * (0.95 + (DARKEST - 0.95) * ink * ink);
    const share = cover * room;
    const grown = std.saturate((share - dot.rank) / (share * 0.16));
    // Past the last dot, those there are grow instead
    return size * std.sqrt(grown) * std.clamp(std.sqrt(share), 1, 2.2);
  };

  const settling = rows.each(root, all, function settle(i) {
    'use gpu';
    const home = homeOf(i);
    const normal = normalOf(i);
    const bead = Bead(beads.$[i]);
    const now = look.$.time;
    const dt = look.$.dt;
    randf.seed2(d.vec2f(d.f32(i), now));
    const luck = randf.sample();
    // The feet come first, the ears late and the eyes last, a little out of step
    const queue = home.y * 0.55 + luck * 0.35 + dotsIn.$[i].paint * 0.2;
    const homing = bead.state === LOOSE && now > bead.wake;

    if (bead.state === PRINTED || homing) {
      bead.print = printed(i, home, normal);
    }

    if (touch.$.kind !== NOTHING) {
      const stroke = touch.$.end - touch.$.start;
      const at = std.select(bead.position, home, bead.state === PRINTED);
      const along = std.saturate(
        std.dot(at - touch.$.start, stroke) / std.max(std.dot(stroke, stroke), 1e-6),
      );
      const apart = at - (touch.$.start + stroke * along);
      const far = std.length(apart);
      const hit = 1 - std.saturate(far / touch.$.reach);
      const throwing =
        (touch.$.push + (apart / std.max(far, 0.02)) * touch.$.blow + randf.inUnitSphere() * 0.6) *
        (std.sqrt(hit) * (0.5 + luck * 0.7));
      if (touch.$.kind === SPILL) {
        if (bead.state === PRINTED) {
          bead.release = now + far / SHOCK + luck * 0.1;
          bead.velocity = throwing + normal * (0.25 + 0.5 * luck);
          // Some under the finger fly off far ahead of the rest
          if (hit > 0 && luck > BURST.from) {
            bead.release = now;
            bead.velocity += (normal + randf.inUnitSphere()) * (BURST.pace * luck);
          }
          // The eyes stay behind for a look at what happened, then pop off one after the other
          const eye = dotsIn.$[i].eye;
          if (eye > 0) {
            bead.release = now + STARE + WINK * d.f32(eye - 1) + luck * 0.08;
            bead.velocity = normal * (1 + luck);
          }
        } else {
          bead.velocity += throwing;
          bead.release = std.select(bead.release, now, hit > 0);
        }
        bead.wake = now + touch.$.hold + queue;
      } else if (hit > 0) {
        if (bead.state === PRINTED) {
          bead.release = now;
          bead.velocity = throwing + normal * 0.5;
        } else {
          bead.velocity += throwing * 0.5;
          bead.release = now;
        }
        bead.wake = now + touch.$.hold + queue * 0.6;
      }
    }

    if (bead.state === PRINTED) {
      bead.position = d.vec3f(home);
      bead.radius +=
        (bead.print - bead.radius) * (1 - std.exp(-dt * (14 + 30 * dotsIn.$[i].paint)));
      bead.round = 0;
      if (bead.release > 0 && now >= bead.release) {
        bead.release = now + 0.07 + luck * 0.1;
        // Some on the head keep their hold and drop one by one, and a few roll over it until the
        // rest are back, so that the blank form still shows
        const high = dotsIn.$[i].home.y;
        if (high > EARS && luck < 0.4) {
          bead.release += 0.4 + luck * 4.5;
        }
        const rolling = std.select(ROLLING.face, ROLLING.ears, high > EARS);
        if (dotsIn.$[i].paper === 0 && dotsIn.$[i].paint === 0 && high > HEAD && luck < rolling) {
          bead.release = bead.wake;
        }
        bead.state = BLANK;
        if (bead.radius > bead.print * 0.3 && bead.radius > look.$.bead * 0.12) {
          bead.state = LOOSE;
        }
      }
    }
    if (bead.state === BLANK) {
      bead.radius *= std.exp(-dt * 20);
      if (now > bead.wake + 1.1) {
        bead.state = PRINTED;
        bead.release = 0;
        bead.radius = 0;
      }
    }
    if (bead.state === LOOSE) {
      adrift.append(0, i);
    }
    beads.$[i] = Bead(bead);

    const facing = std.dot(normal, look.$.eye - home) > 0 || bead.state === LOOSE;
    if (facing && bead.radius > 1e-4) {
      shown.append(0, i);
    }
  });

  const cells = grid.create(root, loose, {
    low: HEAP.low,
    size: HEAP.size,
    sight: CELL,
    item: Seen,
    position: (i) => {
      'use gpu';
      return d.vec3f(beadsIn.$[i].position);
    },
    itemOf: (i) => {
      'use gpu';
      const bead = beadsIn.$[i];
      return Seen({
        position: bead.position,
        radius: bead.radius,
        velocity: bead.velocity,
      });
    },
  });

  /** One step of a bead that falls, bounces, rolls and heaps up. */
  const fall = (i: number, before: d.Infer<typeof Bead>) => {
    'use gpu';
    const bead = Bead(before);
    bead.round += (1 - bead.round) * (1 - std.exp(-STEP * 9));
    // Beads of several sizes heap up without falling into rows
    const kind = std.fract(d.f32(i) * GOLDEN);
    const size = look.$.bead * (1 - VARIED + 2 * VARIED * kind);
    bead.radius += (size - bead.radius) * (1 - std.exp(-STEP * 9));
    if (look.$.time < bead.release) {
      if (dotsIn.$[i].paper === 1) {
        bead.position.y = bead.radius * bead.round;
        return bead;
      }
      const skin = unturned(bead.position, look.$.turn);
      const up = turned(outward(skin), look.$.turn);
      const down = up * up.y - d.vec3f(0, 1, 0);
      bead.position += up * (bead.radius * bead.round - distanceTo(skin));
      bead.position += down * (ROLL * (0.4 + kind) * bead.round * STEP);
      return bead;
    }
    let velocity = bead.velocity - d.vec3f(0, GRAVITY * STEP, 0);
    let position = bead.position + velocity * STEP;

    let shove = d.vec3f();
    let jolt = d.vec3f();
    let touching = d.f32(0);
    if (position.y < HEAP.size.y) {
      const near = d.ref(cells.around(position));
      while (cells.next(near)) {
        if (cells.slot(near) === d.u32(i)) {
          continue;
        }
        const other = cells.neighbour(near);
        const apart = position - other.position;
        const far = std.length(apart);
        const room = bead.radius + other.radius;
        if (far < room && far > 1e-6) {
          const away = apart / far;
          shove += away * ((room - far) * 0.5);
          const closing = std.dot(velocity - other.velocity, away);
          jolt -= away * (std.min(closing, 0) * 0.55);
          touching += 1;
        }
      }
    }
    if (touching > 0) {
      velocity += jolt / std.max(1, touching * 0.6);
      velocity *= 0.94;
      const length = std.length(shove);
      position += shove * (std.min(length, bead.radius * 0.6) / std.max(length, 1e-6));
    }

    const at = unturned(position, look.$.turn);
    const gap = distanceTo(at) - bead.radius;
    const clings = std.fract(kind * 7) < CLINGING.part;
    if (gap < 0 || (clings && gap < bead.radius)) {
      const out = turned(outward(at), look.$.turn);
      if (clings) {
        // Runs down the skin like a drop, showing a shape that has no ink left
        velocity *= std.exp(-STEP * CLINGING.drag * (0.5 + std.fract(kind * 31)));
        velocity -= out * (std.max(std.dot(velocity, out), 0) * 0.35);
      }
      position -= out * std.min(gap, 0);
      const into = std.dot(velocity, out);
      if (into < 0) {
        const kept = std.select(d.f32(0), BOUNCE.form, into < -SOFT);
        velocity -= out * (into * (1 + kept));
        velocity *= 0.995;
      }
    }

    if (position.y < bead.radius) {
      position.y = bead.radius;
      if (velocity.y < -SOFT) {
        struck();
        randf.seed3(position);
        const spin = randf.onUnitCircle() * (velocity.y * 0.22 * randf.sample());
        velocity = d.vec3f(
          velocity.x * 0.8 + spin.x,
          -velocity.y * BOUNCE.paper * (0.7 + 0.5 * randf.sample()),
          velocity.z * 0.8 + spin.y,
        );
      } else {
        velocity.y = std.max(velocity.y, 0);
        velocity *= std.exp(-STEP * 6);
      }
    }
    bead.position = d.vec3f(position);
    bead.velocity = d.vec3f(velocity);
    return bead;
  };

  /** One step of a bead on its way back: over the paper to the form, up its skin, into place. */
  const climb = (i: number, before: d.Infer<typeof Bead>) => {
    'use gpu';
    const bead = Bead(before);
    const since = look.$.time - bead.wake;
    const home = homeOf(i);
    const to = home - bead.position;
    const far = std.length(to);
    const straight = to / std.max(far, 1e-5);

    const at = unturned(bead.position, look.$.turn);
    const gap = distanceTo(at);
    const out = turned(outward(at), look.$.turn);
    const near = 1 - std.smoothstep(0.02, 0.3, gap);
    let heading = d.vec3f(straight);
    // Stay down until the form is in reach, then keep to its skin
    heading.y *= std.select(near, d.f32(1), heading.y < 0);
    heading -= out * (std.dot(heading, out) * near);
    heading -= out * (std.min(gap, 0.2) * 3 * near);
    heading = std.normalize(heading + d.vec3f(1e-5, 0, 0));
    const close = 1 - std.smoothstep(0.03, 0.3, far);
    heading = std.normalize(std.mix(heading, straight, close) + d.vec3f(1e-5, 0, 0));
    const pace = CLIMB * std.smoothstep(0, 0.45, since) * std.min(1, 0.25 + far * 4);
    bead.velocity += (heading * pace - bead.velocity) * (1 - std.exp(-STEP * 12));
    let position = bead.position + bead.velocity * STEP;

    const late = std.saturate((since - LATE) / 0.8);
    position += (home - position) * (1 - std.exp(-STEP * 16 * late * late));

    // Sinks from resting on the skin to lying in it as it arrives
    const arriving = std.smoothstep(0.16, 0.015, std.distance(position, home));
    const lift = bead.radius * (1 - arriving);
    const inside = distanceTo(unturned(position, look.$.turn)) - lift;
    if (inside < 0 && late < 1) {
      position -= out * inside;
    }
    position.y = std.max(position.y, lift);

    const round = 1 - arriving;
    bead.round = std.min(bead.round, std.max(round, bead.round - STEP * 8));
    const size = std.mix(bead.print, look.$.bead, bead.round);
    bead.radius += (size - bead.radius) * (1 - std.exp(-STEP * 20));
    bead.position = d.vec3f(position);
    if (std.distance(position, home) < 0.012 || late >= 1) {
      bead.state = PRINTED;
      bead.release = 0;
      bead.velocity = d.vec3f();
      placed();
    }
    return bead;
  };

  const stepping = rows.each(root, loose, function step(i) {
    'use gpu';
    const bead = Bead(beads.$[i]);
    if (bead.state !== LOOSE) {
      return;
    }
    if (look.$.time > bead.wake) {
      beads.$[i] = climb(i, bead);
    } else {
      beads.$[i] = fall(i, bead);
    }
  });

  const sources = root.createReadonly(d.arrayOf(d.vec4f, capacity));
  sources.write(places);
  const measuring = rows.each(root, all, function place(i) {
    'use gpu';
    dotsOut.$[i] = measure(sources.$[i], (d.f32(i) + 0.5) / capacity);
  });

  return {
    /** Moves the sampled places onto the form, once, after compiling. */
    measure(pass: TgpuComputePass) {
      measuring.dispatch(pass);
    },
    /** Reads the touch, prints the dots and lists what is loose, once a frame. */
    prepare(pass: TgpuComputePass) {
      settling.dispatch(pass);
      shown.finish(pass);
      adrift.finish(pass);
    },
    step(pass: TgpuComputePass) {
      cells.sort(pass);
      stepping.dispatch(pass);
    },
    shown: shown.groups[0],
    bead: (i: number) => {
      'use gpu';
      return Bead(beadsIn.$[i]);
    },
    normalOf,
  };
}
export type Beads = ReturnType<typeof createBeads>;
