// The cat's motion, without a GPU: the hips chase the chest along the trail, paws are planted and
// step, the tail trails last, and postures are blended over all of it

import { clock } from '@typegpu/kit';
import { d } from 'typegpu';
import { BACK, SPINE, TAIL } from './cat.ts';
import { createTrail, type Knot } from './trail.ts';

/** How the cat holds itself, in board units over the floor and along the trail. */
interface Posture {
  readonly hips: number;
  readonly middle: number;
  readonly chest: number;
  /** Trail from the hips to the chest. */
  readonly long: number;
  /** The head over and ahead of the chest. */
  readonly over: number;
  readonly ahead: number;
  /** The tail: up like a question mark, hanging, or laid around the paws. The rest drags. */
  readonly lift: number;
  readonly hang: number;
  readonly wrap: number;
}

export const POSTURES = {
  stand: {
    hips: 0.32,
    middle: 0.31,
    chest: 0.32,
    long: 0.42,
    over: 0.17,
    ahead: 0.16,
    lift: 0.85,
    hang: 0,
    wrap: 0,
  },
  slink: {
    hips: 0.33,
    middle: 0.27,
    chest: 0.27,
    long: 0.46,
    over: 0.12,
    ahead: 0.2,
    lift: 0.2,
    hang: 0,
    wrap: 0,
  },
  sit: {
    hips: 0.14,
    middle: 0.22,
    chest: 0.32,
    long: 0.21,
    over: 0.21,
    ahead: 0.05,
    lift: 0,
    hang: 0,
    wrap: 1,
  },
  /** Sits with its tail still where it came from. */
  smug: {
    hips: 0.14,
    middle: 0.22,
    chest: 0.32,
    long: 0.21,
    over: 0.2,
    ahead: 0.05,
    lift: 0,
    hang: 0,
    wrap: 0,
  },
  perch: {
    hips: 0.15,
    middle: 0.23,
    chest: 0.32,
    long: 0.3,
    over: 0.2,
    ahead: 0.04,
    lift: 0,
    hang: 0,
    wrap: 1,
  },
  sleep: {
    hips: 0.15,
    middle: 0.17,
    chest: 0.14,
    long: 0.32,
    over: 0.09,
    ahead: 0.08,
    lift: 0,
    hang: 0,
    wrap: 1,
  },
  long: {
    hips: 0.28,
    middle: 0.27,
    chest: 0.27,
    long: 3.35,
    over: 0.16,
    ahead: 0.17,
    lift: 0.9,
    hang: 0,
    wrap: 0,
  },
} satisfies Record<string, Posture>;
export type PostureName = keyof typeof POSTURES;

const RADII = { hips: 0.15, middle: 0.12, chest: 0.125, neck: 0.1, head: 0.245, tail: 0.045 };
const LEG = { top: 0.06, middle: 0.046, paw: 0.043, apart: 0.07 };
/** Length of a tail joint. */
const LINK = 0.112;
/** Where a paw is planted ahead of its joint, how far it may fall behind, and its step. */
const GAIT = { lead: 0.07, stride: 0.12, seconds: 0.15, lift: 0.07, over: 0.15 };

type Point = [number, number, number];
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
/** The gutter nearest to `x`. */
const bar = (x: number) => Math.round(x - 0.5) + 0.5;
const saturate = (x: number) => Math.max(0, Math.min(1, x));

export function createRig(start: Knot, heading: number) {
  const trail = createTrail(start, heading);
  let chest = 0;
  let speed = 0;
  let hips = -POSTURES.sit.long;
  let chase = 0;
  let top = 2;
  let time = 0;
  const now: { -readonly [K in keyof Posture]: number } = { ...POSTURES.sit };
  let posture: Posture = POSTURES.sit;
  /** The posture taken once the chest arrives. */
  let after: Posture = POSTURES.sit;
  /** Whether it holds a paw up, all but stopping, or has slapped it down where it was held. */
  let held: 'up' | 'down' | undefined;
  /** Seconds since something shook it. */
  let shaken = 9;

  const paws = Array.from({ length: 4 }, () => ({
    at: [start.x, start.y, start.z] as Point,
    from: [0, 0, 0] as Point,
    step: 1,
    lift: 0,
  }));
  let placed = false;
  const tail = Array.from({ length: TAIL }, (): Point => [start.x, start.y, start.z]);
  const head: Point = [start.x, start.y + 0.5, start.z];
  const facing: Point = [0, 0, 1];
  const face = { lid: 0.35, pupil: 0.3, ears: 0, wink: 0 };
  const mood = { lid: 0.35, pupil: 0.3, ears: 0, wink: 0 };
  let blink = 1.4;
  /** What the cat looks at. */
  const target: Point = [0, 0, 3];

  const body = {
    spine: Array.from({ length: SPINE }, () => d.vec4f()),
    tail: Array.from({ length: TAIL }, () => d.vec4f()),
    legs: Array.from({ length: 12 }, () => d.vec4f()),
    head: d.vec4f(),
    right: d.vec3f(1, 0, 0),
    up: d.vec3f(0, 1, 0),
    ahead: d.vec3f(0, 0, 1),
    gaze: d.vec2f(),
    lid: 0,
    wink: 0,
    pupil: 0.3,
    ears: 0,
    bounds: d.vec4f(),
    depth: d.vec2f(),
  };

  /** A joint of the body `s` along the trail and `height` over it, with the way it goes there. */
  const joint = (s: number, height: number) => {
    const at = trail.at(s);
    const [a, b] = [trail.at(s - 0.05), trail.at(s + 0.05)];
    const way: Point = [b.x - a.x, b.y - a.y, b.z - a.z];
    const long = Math.hypot(...way) || 1;
    way.forEach((value, i) => (way[i] = value / long));
    const flat = Math.hypot(way[0], way[2]);
    return {
      way,
      flat,
      ground: at.ground,
      floor: at,
      point: [at.x, at.y + height * mix(0.5, 1, flat), at.z + 0.05 * (1 - flat)] as Point,
    };
  };

  const moveTail = (dt: number) => {
    const root = joint(hips, now.hips);
    const side = Math.sign(root.way[0]) || 1;
    const drag = saturate(1 - now.lift - now.hang - now.wrap);
    let [up, over, hang, fall] = [0, 0, 0, 0];
    for (let i = 0; i < TAIL; i++) {
      const share = i / (TAIL - 1);
      const wave = Math.sin(time * 2.1 - i * 0.55);
      const behind = joint(hips - 0.08 - i * LINK, 0);
      const goal: Point = [0, 0, 0];
      const add = (weight: number, x: number, y: number, z: number) => {
        goal[0] += x * weight;
        goal[1] += y * weight;
        goal[2] += z * weight;
      };
      // Dragged along the way the cat came, sinking to the floor
      add(
        drag,
        behind.point[0],
        behind.point[1] + mix(now.hips, 0.055, saturate(share * 2.2)),
        behind.point[2] + wave * 0.02 * share,
      );
      const [x, y, z] = root.point;
      const raised =
        0.35 + share * 1.7 + (share > 0.65 ? (share - 0.65) * 3.6 : 0) + wave * 0.16 * share;
      if (i > 0) {
        up += Math.sin(raised) * LINK;
        over += Math.cos(raised) * LINK;
        const drop = 0.2 - share * 3.2 + wave * 0.2 * share;
        hang += Math.cos(Math.max(-1.5, drop)) * LINK;
        fall += Math.sin(Math.max(-1.5 + wave * 0.12, drop)) * LINK;
      }
      add(now.lift, x - side * (0.08 + over), y + 0.03 + up, z);
      add(now.hang, x - side * (0.08 + hang * 0.8), y - 0.02 + fall, z + 0.3 * saturate(share * 3));
      // Around the haunches and over the paws, the tip still tapping
      const turn = Math.PI * (1 - share * 1.15);
      add(
        now.wrap,
        x + side * (0.12 + Math.cos(turn) * 0.27),
        root.floor.y +
          mix(0.1, 0.05, share) +
          Math.max(0, wave) * 0.05 * Math.max(0, share - 0.6) * 2.5,
        z + 0.04 + Math.sin(Math.min(turn, Math.PI)) * 0.2,
      );
      const rate = clock.ease(dt, mix(26, 9, share));
      const point = tail[i]!;
      for (let k = 0; k < 3; k++) point[k]! += (goal[k]! - point[k]!) * (placed ? rate : 1);
      body.tail[i]!.x = point[0];
      body.tail[i]!.y = point[1];
      body.tail[i]!.z = point[2];
      body.tail[i]!.w = RADII.tail * (1 - share * 0.25);
    }
  };

  const moveLegs = (dt: number) => {
    paws.forEach((paw, i) => {
      const front = i < 2;
      const near = i % 2 === 0 ? 1 : -1;
      const s = front ? chest + 0.01 : hips;
      const from = joint(s, (front ? now.chest : now.hips) - 0.04);
      const across: Point = [-from.way[2] * near, 0, Math.abs(from.way[0]) * near || near];
      const root: Point = [
        from.point[0] + across[0] * LEG.apart,
        from.point[1],
        from.point[2] + across[2] * LEG.apart,
      ];
      const low = saturate(1 - (front ? now.chest : now.hips) / 0.3);
      const lead = GAIT.lead * (speed > 0.15 ? 1.5 : 0.35) + (front ? 0.02 : 0.02 + low * 0.2);
      const under = trail.at(Math.min(s + lead, trail.end + 0.12));
      const home: Point = [
        under.x + across[0] * LEG.apart + from.way[0] * Math.max(0, s + lead - trail.end),
        under.y + LEG.paw,
        under.z + across[2] * LEG.apart * (front ? 0.9 : 1.15),
      ];

      const on = from.ground > 0.75 && under.ground > 0.75;
      if (!placed) paw.at = [...home];
      if (held && i === 0) {
        // Low over a gutter on the way, high over the button at its end
        const drop = trail.end - chest > 0.1 ? 0.17 : 0.03;
        const goal = [
          root[0] + Math.sign(from.way[0]) * 0.46,
          held === 'up' ? root[1] - drop + Math.sin(time * 9) * 0.01 : under.y - 0.03,
          root[2] + 0.1,
        ];
        const rate = clock.ease(dt, held === 'up' ? 20 : 34);
        for (let k = 0; k < 3; k++) paw.at[k]! += (goal[k]! - paw.at[k]!) * rate;
        paw.step = 1;
      } else if (!on) {
        // In the air, legs reach out along the way and to both sides of a climb, or down to land
        const falls = Math.max(0, -from.way[1]);
        const reach = front ? 0.17 + falls * 0.14 : -0.17;
        const rate = clock.ease(dt, 22);
        const loose = [0, 1, 2].map(
          (k) =>
            root[k]! +
            from.way[k]! * reach +
            (k === 0 ? near * 0.13 * (1 - from.flat) : 0) +
            (k === 1 ? -0.1 * from.flat : 0) +
            (k === 2 ? 0.02 : 0),
        );
        for (let k = 0; k < 3; k++) paw.at[k]! += (loose[k]! - paw.at[k]!) * rate;
        paw.step = 1;
      } else if (paw.step < 1) {
        paw.step = Math.min(
          1,
          paw.step + dt / (GAIT.seconds / Math.max(0.7, Math.min(1.8, speed))),
        );
        const t = paw.step * paw.step * (3 - 2 * paw.step);
        for (let k = 0; k < 3; k++) paw.at[k] = mix(paw.from[k]!, home[k]!, t);
        paw.at[1] += Math.sin(Math.PI * paw.step) * paw.lift;
      } else {
        const off = Math.hypot(home[0] - paw.at[0], home[1] - paw.at[1], home[2] - paw.at[2]);
        const other = paws[i ^ 1]!;
        if (off > GAIT.stride * (speed > 0.15 ? 1 : 0.35) && (other.step >= 0.55 || off > 0.3)) {
          paw.from = [...paw.at];
          paw.step = 0;
          // A high, careful step over a gutter
          const crossing = (paw.at[0] - bar(home[0])) * (home[0] - bar(home[0])) < 0.002;
          paw.lift = crossing && front ? GAIT.over : GAIT.lift;
        }
      }

      const middle = body.legs[i * 3 + 1]!;
      const bend = front ? -0.025 : -0.05;
      const [a, b, c] = [body.legs[i * 3]!, middle, body.legs[i * 3 + 2]!];
      const fold = saturate(0.24 - Math.hypot(root[0] - paw.at[0], root[1] - paw.at[1])) * 0.5;
      a.x = root[0];
      a.y = root[1];
      a.z = root[2];
      b.x = mix(root[0], paw.at[0], 0.55) + from.way[0] * (bend - fold * (front ? -1 : 1));
      b.y = mix(root[1], paw.at[1], 0.55);
      b.z = mix(root[2], paw.at[2], 0.55);
      c.x = paw.at[0];
      c.y = paw.at[1];
      c.z = paw.at[2];
      a.w = front ? LEG.top : LEG.top * mix(1.5, 1.8, low);
      b.w = LEG.middle;
      c.w = LEG.paw;
    });
  };

  const moveHead = (dt: number) => {
    const from = joint(chest, now.chest);
    const stride = speed > 0.15 ? Math.sin(chest * 24) * 0.012 : Math.sin(time * 1.7) * 0.006;
    // Asleep, the head lies on the paws, in front of the body
    const doze = posture === POSTURES.sleep ? 1 : 0;
    // On the way down it is held back, so that the paws land first
    const falls = Math.max(0, -from.way[1]);
    // Looks up from a paw that it holds out
    const lifted = held === 'up' && trail.end - chest > 0.1 ? 0.07 : 0;
    const goal: Point = [
      from.point[0] + from.way[0] * now.ahead,
      from.point[1] +
        now.over * mix(0.35, 1, Math.max(from.flat, falls)) +
        Math.max(from.way[1], 0) * now.ahead +
        stride +
        lifted,
      from.point[2] + from.way[2] * now.ahead + 0.05 + doze * 0.15,
    ];
    const rate = placed ? clock.ease(dt, 20) : 1;
    for (let k = 0; k < 3; k++) head[k]! += (goal[k]! - head[k]!) * rate;

    // The face stays towards us, whatever the cat looks at
    const [x, y] = [target[0] - head[0], target[1] - head[1]];
    const far = Math.hypot(x, y) || 1;
    const turn = Math.min(1, far) / far;
    const walk = saturate(speed / 1.5) * 0.55;
    const wanted: Point = [x * turn * 0.62 + from.way[0] * walk, y * turn * 0.42 - 0.04, 1];
    const pace = clock.ease(dt, 9);
    for (let k = 0; k < 3; k++) facing[k]! += (wanted[k]! - facing[k]!) * (placed ? pace : 1);
    const long = Math.hypot(...facing);
    const [fx, fy, fz] = [facing[0] / long, facing[1] / long, facing[2] / long];
    const roll = Math.sin(time * 0.8) * 0.04 + fx * 0.16 + doze * 0.18;
    const level = Math.hypot(fx, fz);
    const [rx, rz] = [fz / level, -fx / level];
    // up = ahead × right, then both rolled about the way ahead
    const [ux, uy, uz] = [fy * rz, fz * rx - fx * rz, -fy * rx];
    const [c, s] = [Math.cos(roll), Math.sin(roll)];
    body.right.x = rx * c - ux * s;
    body.right.y = -uy * s;
    body.right.z = rz * c - uz * s;
    body.up.x = ux * c + rx * s;
    body.up.y = uy * c;
    body.up.z = uz * c + rz * s;
    body.ahead.x = fx;
    body.ahead.y = fy;
    body.ahead.z = fz;
    body.head.x = head[0];
    body.head.y = head[1];
    body.head.z = head[2];
    body.head.w = RADII.head;
    body.gaze.x += (Math.max(-1, Math.min(1, x * 1.3)) - body.gaze.x) * clock.ease(dt, 16);
    body.gaze.y += (Math.max(-1, Math.min(1, y * 1.3)) - body.gaze.y) * clock.ease(dt, 16);

    blink -= dt;
    if (blink < -0.13) blink = 1.6 + Math.random() * 2.6;
    for (const key of ['lid', 'pupil', 'ears', 'wink'] as const)
      face[key] += (mood[key] - face[key]) * clock.ease(dt, key === 'wink' ? 20 : 9);
    body.lid = blink < 0 ? 1.1 : face.lid;
    body.wink = face.wink;
    body.pupil = face.pupil;
    body.ears = face.ears;
  };

  /** Fits the board's rectangle that rays must hit to every joint, as the eye sees it. */
  const bound = (eye: d.v3f) => {
    const box = [1e3, 1e3, -1e3, -1e3];
    const deep = [1e3, -1e3];
    const add = (point: d.v4f, r: number) => {
      // Its near and its far side lie apart on the board
      for (const z of [point.z - r, point.z + r]) {
        const near = eye.z / (eye.z - z);
        const x = eye.x + (point.x - eye.x) * near;
        const y = eye.y + (point.y - eye.y) * near;
        const reach = r * near + 0.02;
        box[0] = Math.min(box[0]!, x - reach);
        box[1] = Math.min(box[1]!, y - reach);
        box[2] = Math.max(box[2]!, x + reach);
        box[3] = Math.max(box[3]!, y + reach);
      }
      deep[0] = Math.min(deep[0]!, point.z - r);
      deep[1] = Math.max(deep[1]!, point.z + r);
    };
    for (const point of body.spine) add(point, point.w * 1.3);
    for (const point of body.legs) add(point, point.w * 1.6);
    for (const point of body.tail) add(point, point.w * 1.2);
    add(body.head, RADII.head * 1.75);
    body.bounds.x = box[0]!;
    body.bounds.y = box[1]!;
    body.bounds.z = box[2]!;
    body.bounds.w = box[3]!;
    body.depth.x = deep[0]!;
    body.depth.y = deep[1]!;
  };

  return {
    body,
    head,
    /** Where the last joint of the tail is. */
    tip: tail[TAIL - 1]!,
    mood,
    target,
    trail,
    get speed() {
      return speed;
    },
    /** Whether the chest is where the way ends. */
    get arrived() {
      return trail.end - chest < 0.04;
    },
    /** Whether the hips have caught up too. */
    get gathered() {
      return this.arrived && chest - hips < now.long + 0.12;
    },
    /** Goes along `points`, holding itself as `going` on the way and as `rests` at their end. */
    go(points: readonly Knot[], options: { pace: number; going: PostureName; rests: PostureName }) {
      trail.extend(points);
      held = undefined;
      top = options.pace;
      posture = POSTURES[options.going];
      after = POSTURES[options.rests];
    },
    /** Takes a posture where it is. */
    hold(name: PostureName) {
      after = POSTURES[name];
      if (this.arrived) posture = after;
    },
    /** Whether the slap of that paw has landed. */
    get planted() {
      return held === 'down' && paws[0]!.at[1] < trail.at(chest).y + 0.02;
    },
    /** Holds the near front paw up in the air, or puts it down with a dip of the shoulder. */
    poise(on: boolean) {
      if (held === 'up' && !on) now.chest -= 0.06;
      held = on ? 'up' : undefined;
    },
    /** Slaps the held paw down and leaves it there. */
    slap() {
      held = 'down';
    },
    /** Sends a ripple down its back. */
    shake() {
      shaken = 0;
    },

    update(dt: number, eye: d.v3f) {
      time += dt;
      const left = trail.end - chest;
      speed += (Math.min(held ? 0.3 : top, left * 7) - speed) * clock.ease(dt, 11);
      chest = Math.min(trail.end, chest + speed * dt);
      if (left < 0.28) posture = after;
      const settle = clock.ease(dt, 8);
      for (const key of Object.keys(now) as (keyof Posture)[])
        now[key] += (posture[key] - now[key]) * settle;

      const behind = chest - now.long - hips;
      const wanted = Math.max(-0.5, Math.min(top * 1.5 + 1, behind * 5.5));
      chase += (wanted - chase) * clock.ease(dt, 9);
      hips = Math.min(chest - 0.1, hips + chase * dt);

      // The body is as thick as it is long, and no thicker
      const long = Math.max(0.2, chest - hips);
      const thin = Math.min(1.08, Math.max(0.74, (0.4 / long) ** 0.15));
      const arch = Math.min(0.2, Math.max(0, long - 0.55) * 0.09);
      // Stretched up a wall it bows, and a ripple runs from the shoulders to the hips
      shaken += dt;
      const bow = 0.13 * saturate((long - 0.9) / 1.4);
      const front = 1.15 - shaken / 0.38;
      for (let i = 0; i < BACK; i++) {
        const share = i / (BACK - 1);
        const height =
          share < 0.5
            ? mix(now.hips, now.middle, share * 2)
            : mix(now.middle, now.chest, share * 2 - 1);
        const { point, flat, way } = joint(
          mix(hips, chest, share),
          height + Math.sin(Math.PI * share) * arch,
        );
        const at = body.spine[i]!;
        const ripple = 0.07 * saturate(long - 0.5) * Math.exp(-(((share - front) / 0.16) ** 2));
        const aside = Math.sin(Math.PI * share) * bow * (1 - flat) + ripple;
        at.x = point[0] + aside * Math.abs(way[1]);
        at.y = point[1] + aside * flat;
        at.z = point[2];
        // Haunches and shoulders keep their size, the waist between them stretches thin
        const ends = Math.abs(share * 2 - 1) ** 3;
        const full = share < 0.5 ? RADII.hips : RADII.chest;
        at.w = mix(RADII.middle * thin, full * Math.sqrt(thin), ends);
      }
      moveHead(dt);
      const [breast, neck, nape] = body.spine.slice(BACK - 1) as [d.v4f, d.v4f, d.v4f];
      for (const [at, t] of [
        [neck, 0.4],
        [nape, 0.75],
      ] as const) {
        at.x = mix(breast.x, head[0], t);
        at.y = mix(breast.y, head[1], t);
        at.z = mix(breast.z, head[2] - 0.04, t);
        at.w = RADII.neck;
      }
      moveLegs(dt);
      moveTail(dt);
      bound(eye);
      placed = true;
    },
  };
}
export type Rig = ReturnType<typeof createRig>;
