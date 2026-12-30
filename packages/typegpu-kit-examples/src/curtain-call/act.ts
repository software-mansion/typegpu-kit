// The show as a function of its time, so scrubbing plays it either way. Everything is in world
// units on the stage, seen from the house: x to the right, z towards the audience

export type V3 = [number, number, number];

/** Seconds the show lasts. */
export const DURATION = 11;
/** The show's seconds, and the beats of the act they fall on: it hurries to the nose. */
const PACE = [
  [0, 0], [0.7, 1.45], [1.2, 2.3], [2.5, 4.4], [3, 5.2], [3.7, 6.05], [4.6, 6.85], [5.5, 8.1],
  [6, 8.6], [6.5, 9.4], [7.2, 10.25], [7.7, 10.85], [DURATION, 14],
] as const;
/** The beat of the act `seconds` into the show. */
export function beatAt(seconds: number) {
  let k = 1;
  while (k < PACE.length - 1 && PACE[k]![0] < seconds) k++;
  const [from, a] = PACE[k - 1]!;
  const [until, b] = PACE[k]!;
  return a + (b - a) * Math.min(1, Math.max(0, (seconds - from) / (until - from)));
}
/** The beat at which the rabbit has the stage to itself. */
export const SWAP = 7.4;

/** Height of the boards, and where the hat stands: the middle of its mouth. */
export const FLOOR = -0.84;
export const HAT: V3 = [0.4, -0.27, -0.78];

/** Where the joints of either performer are. A scale of 0 hides one. */
export interface Figure {
  scale: number;
  hips: V3;
  chest: V3;
  head: V3;
  /** The way the face points, and the way the eyes look. */
  face: V3;
  gaze: V3;
  hands: [V3, V3];
  feet: [V3, V3];
  /** The magician's nose tip, from his face; the rabbit's ear tips, from its crown. */
  nose: V3;
  ears: [V3, V3];
  /** How wide the eyes are, from 0, shut, to 1.4, startled. */
  wide: number;
  /** How far the mouth is open. */
  mouth: number;
  /** How stout the body is, 1 but for the squeeze into a hat. */
  girth: number;
  /** Whether it is in the hat. */
  tucked: boolean;
}

export interface Cast {
  magician: Figure;
  rabbit: Figure;
  /** How the hat leans to the side and how much it is squashed. */
  hat: { lean: number; squash: number };
}

type Key<N extends number[]> = readonly [time: number, ...value: N];

const smooth = (t: number) => t * t * (3 - 2 * t);

/** Eases between keys, held before the first and after the last. */
function along<N extends number[]>(time: number, keys: readonly Key<N>[]): N {
  let k = 0;
  while (k < keys.length - 1 && keys[k + 1]![0] <= time) k++;
  const [from, ...a] = keys[k]!;
  const next = keys[Math.min(k + 1, keys.length - 1)]!;
  const [until, ...b] = next;
  const t = until > from ? smooth(Math.min(1, Math.max(0, (time - from) / (until - from)))) : 0;
  return a.map((v, i) => v + ((b[i] ?? v) - v) * t) as N;
}

const add = (a: V3, x: number, y: number, z: number): V3 => [a[0] + x, a[1] + y, a[2] + z];
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const mix3 = (a: V3, b: V3, t: number): V3 => [
  mix(a[0], b[0], t),
  mix(a[1], b[1], t),
  mix(a[2], b[2], t),
];
const TAU = Math.PI * 2;
/** Stands the magician at `x`, as he waits between his moves. */
export function standing(x: number, z: number, time: number): Figure {
  const breath = Math.sin(time * 2.4) * 0.006;
  return {
    scale: 1,
    hips: [x, FLOOR + 0.27, z],
    chest: [x, FLOOR + 0.5 + breath, z],
    head: [x, FLOOR + 0.79 + breath, z + 0.02],
    face: [0, 0, 1],
    gaze: [0, 0, 1],
    hands: [
      [x - 0.27, FLOOR + 0.36, z + 0.05],
      [x + 0.27, FLOOR + 0.36, z + 0.05],
    ],
    feet: [
      [x - 0.1, FLOOR + 0.035, z + 0.04],
      [x + 0.1, FLOOR + 0.035, z + 0.04],
    ],
    nose: [0, 0, 0.27],
    ears: [
      [-0.1, 0.36, -0.02],
      [0.1, 0.36, -0.02],
    ],
    wide: Math.sin(time * 1.7) > 0.985 ? 0.08 : 1,
    mouth: 0,
    girth: 1,
    tucked: false,
  };
}

const HOME = -0.3;
const DEPTH = -0.72;

function magicianAt(t: number): Figure {
  const him = standing(HOME, DEPTH, t);
  const [step, lean, dip] = along<[number, number, number]>(t, [
    [0, 0, 0, 0],
    [0.35, 0, 0, 0],
    [0.7, 0, 0.02, 0.2],
    [1.15, 0, 0, 0],
    [1.5, 0.16, 0.07, 0.03],
    [2.3, 0.16, 0.08, 0.05],
    [2.6, 0.12, -0.08, 0],
    [4.3, 0.1, -0.12, 0],
    [4.55, -0.2, -0.16, 0.02],
    [5, -0.12, 0, 0],
    [5.6, 0.2, 0.17, -0.03],
    [6.8, 0.2, 0.16, -0.02],
  ]);
  him.hips[0] += step;
  him.chest[0] += step + lean * 0.55;
  him.head[0] += step + lean;
  him.chest[1] -= dip * 0.35;
  him.head[1] -= dip;
  him.head[2] += dip * 0.6;
  him.chest[2] += dip * 0.3;
  for (const foot of him.feet) foot[0] += step;

  const [fx, fy, fz] = along<V3>(t, [
    [0, 0, 0.05, 1],
    [0.7, 0, -0.5, 1],
    [1.1, 0, 0, 1],
    [1.45, 0.6, -0.25, 0.75],
    [2.3, 0.65, -0.3, 0.7],
    [2.6, 0.55, 0.05, 0.8],
    [4.3, 0.5, 0.1, 0.8],
    [4.6, 0.35, 0.3, 0.9],
    [5, 0.55, -0.1, 0.85],
    [5.6, 0.72, -0.62, 0.4],
    [6.1, 0.72, -0.62, 0.4],
    [6.35, 0.62, -0.42, 0.7],
  ]);
  him.face = [fx, fy, fz];
  him.gaze = along<V3>(t, [
    [0, 0, 0, 1],
    [1.1, 0, 0, 1],
    [1.4, 0.8, -0.4, 0.5],
    [1.9, 0.1, 0.1, 1],
    [2.4, 0.7, -0.2, 0.7],
    [4.4, 0.6, 0, 0.8],
    [5.2, 0.8, -0.5, 0.5],
    [6.05, 0.8, -0.6, 0.4],
    [6.25, -0.25, 0.25, 1],
    [6.9, -0.25, 0.25, 1],
  ]);
  him.wide = Math.max(him.wide, 0.1);
  if (t > 4.4 && t < 5) him.wide = 1.35;
  if (t > 6.05) him.wide = 1.45;

  const strain = t > 2.6 && t < 4.4 ? Math.sin(t * 27) * 0.008 + Math.sin(t * 5.2) * 0.035 : 0;
  him.head[0] -= strain;
  him.chest[0] -= strain * 0.6;
  him.mouth = t > 2.6 && t < 4.4 ? 0.5 : t > 6.1 ? 1 : 0;

  const [x, y, z] = him.chest;
  // Left hand, then right: a flourish, a rummage, a tug, a stagger and a lean on the brim
  const left = along<V3>(t, [
    [0, x - 0.3, y + 0.28, z + 0.1],
    [0.3, x - 0.42, y + 0.36, z + 0.1],
    [0.7, x - 0.36, y - 0.05, z + 0.2],
    [1.1, x - 0.3, y + 0.2, z + 0.1],
    [1.5, x - 0.27, y - 0.12, z + 0.1],
    [2.3, x - 0.27, y - 0.1, z + 0.1],
  ]);
  const right = along<V3>(t, [
    [0, x + 0.3, y + 0.28, z + 0.1],
    [0.3, x + 0.42, y + 0.36, z + 0.1],
    [0.7, x + 0.12, y - 0.04, z + 0.26],
    [1.1, x + 0.3, y + 0.24, z + 0.1],
    [1.55, HAT[0] - 0.02, HAT[1] - 0.1, HAT[2]],
    [2.25, HAT[0] - 0.02, HAT[1] - 0.1, HAT[2]],
  ]);
  if (t > 1.55 && t < 2.25) {
    right[0] += Math.sin(t * 19) * 0.03;
    right[1] += Math.sin(t * 23) * 0.025;
  }
  const tug = along<[number]>(t, [[2.25, 0], [2.5, 1], [4.38, 1], [4.5, 0]])[0];
  const [ear, other] = tugged(t);
  him.hands = [mix3(left, add(other, 0, -0.05, 0.02), tug), mix3(right, add(ear, 0, -0.04, 0.02), tug)];
  const flung = along<[number]>(t, [[4.4, 0], [4.55, 1], [5, 0.7], [5.4, 0]])[0];
  him.hands = [
    mix3(him.hands[0], [x - 0.36, y + 0.32, z + 0.1], flung),
    mix3(him.hands[1], [x + 0.24, y + 0.4, z + 0.1], flung),
  ];
  const leaning = along<[number]>(t, [[5.1, 0], [5.6, 1]])[0];
  him.hands = [
    mix3(him.hands[0], [x - 0.24, y - 0.02, z + 0.16], leaning),
    mix3(him.hands[1], [HAT[0] - 0.2, HAT[1] + 0.02, HAT[2] + 0.12], leaning),
  ];

  // The paws have him by the nose: he stretches, then goes in head first
  const pulled = along<[number]>(t, [[6.05, 0], [6.3, 1]])[0];
  if (pulled > 0) {
    const jerk = Math.sin(t * 31) * 0.012 * pulled;
    const tip: V3 = [HAT[0] - 0.02 + jerk, HAT[1] + 0.05, HAT[2] + 0.02];
    const own = him.face.map((v, i) => him.head[i]! + v * 0.3) as V3;
    const to = mix3(own, tip, pulled);
    him.nose = [to[0] - him.head[0], to[1] - him.head[1], to[2] - him.head[2]];
  } else {
    him.nose = [fx * 0.29, fy * 0.29, fz * 0.29];
  }
  const down = along<[number]>(t, [[6.85, 0], [7.3, 1]])[0];
  if (down > 0) {
    const legs = Math.min(1, down * 1.6);
    const sink = Math.max(0, (t - 7.25) / 0.75);
    const kick = Math.sin(t * 34) * 0.07;
    const into: V3 = [HAT[0], HAT[1] - 0.2, HAT[2]];
    him.head = mix3(him.head, into, Math.min(1, down * 1.5));
    him.chest = mix3(him.chest, into, Math.min(1, down * 1.25));
    him.hips = mix3(add(him.hips, 0, down * 0.35 * (1 - down), 0), into, down * down);
    him.hands = [mix3(him.hands[0], into, legs), mix3(him.hands[1], into, legs)];
    const up = 0.34 * (1 - Math.min(1, sink) ** 2);
    const lift = Math.sin(Math.PI * Math.min(1, down)) * 0.4;
    him.feet = [
      mix3(him.feet[0], [HAT[0] - 0.07 + kick, HAT[1] + up - 0.12, HAT[2] + 0.03], down),
      mix3(him.feet[1], [HAT[0] + 0.08 + kick, HAT[1] + up - 0.1, HAT[2] - 0.02], down),
    ];
    for (const foot of him.feet) foot[1] += lift * (1 - down);
    him.nose = mix3(him.nose, [0, -0.1, 0], down);
    him.girth = 1 - 0.75 * Math.max(0, down * 2 - 1);
    him.tucked = down > 0.85;
    if (sink >= 1) him.scale = 0;
  }
  // His nose is what is left of him in the hat
  if (t > 11.2) {
    him.scale = 1;
    const out = along<[number]>(t, [[11.2, 0], [11.5, 1]])[0];
    him.nose = [0.02 + Math.sin(t * 9) * 0.02, 0.17 + out * 0.17, 0.02];
    him.feet = [[HAT[0], HAT[1] - 0.2, HAT[2]], [HAT[0], HAT[1] - 0.2, HAT[2]]];
  }
  return him;
}

/** Where the rabbit's ear tips are as they are pulled from the hat. */
function tugged(t: number): [V3, V3] {
  const [out] = along<[number]>(t, [[2.2, 0], [2.6, 1], [4.38, 1.15], [4.5, 0]]);
  const strain = Math.sin(t * 27) * 0.008 + Math.sin(t * 5.2) * 0.045;
  const pull = Math.max(0, out);
  return [
    [HAT[0] - 0.13 * pull - strain, HAT[1] - 0.12 + 0.36 * pull + strain * 0.6, HAT[2] + 0.03],
    [HAT[0] - 0.24 * pull - strain, HAT[1] - 0.12 + 0.3 * pull + strain * 0.6, HAT[2] + 0.05],
  ];
}

function rabbitAt(t: number): Figure {
  const it = standing(HAT[0], HAT[2], t);
  const inside: V3 = [HAT[0], HAT[1] - 0.16, HAT[2]];
  it.girth = 0.25;
  it.tucked = t < 9.7;
  it.hips = inside;
  it.chest = inside;
  it.head = [...inside];
  it.feet = [inside, inside];
  it.hands = [inside, inside];
  if (t < 4.6) {
    const [a, b] = tugged(t);
    it.ears = [
      [b[0] - inside[0], b[1] - inside[1], b[2] - inside[2]],
      [a[0] - inside[0], a[1] - inside[1], a[2] - inside[2]],
    ];
    return it;
  }
  it.ears = [[-0.06, 0.1, 0], [0.06, 0.1, 0]];
  if (t < 8.2) {
    const [out] = along<[number]>(t, [[5.85, 0], [6.05, 1], [6.85, 1], [7.1, 0]]);
    it.hands = [
      [HAT[0] - 0.08, HAT[1] - 0.14 + out * 0.2, HAT[2] + 0.03],
      [HAT[0] + 0.05, HAT[1] - 0.14 + out * 0.2, HAT[2] + 0.05],
    ];
    return it;
  }

  // Up out of the hat, a hop to the front, and two bows
  const [rise] = along<[number]>(t, [[8.2, 0], [8.6, 0.45], [9.1, 0.45], [9.6, 1]]);
  const [x, y, z] = along<V3>(t, [
    [9.6, HAT[0], HAT[1] - 0.02, HAT[2]],
    [9.95, 0.18, 0.12, -0.7],
    [10.25, -0.02, FLOOR + 0.24, -0.62],
  ]);
  const jump = t > 10.25 && t < 10.7 ? Math.sin(((t - 10.25) / 0.45) * Math.PI) * 0.1 : 0;
  const [bow] = along<[number]>(t, [
    [10.8, 0], [11.15, 1], [11.6, 1], [11.95, 0], [12.4, 0], [12.7, 1], [13.1, 1], [13.45, 0],
  ]);
  const hips: V3 = [x, y - 0.18 * (1 - rise) + jump, z];
  const landed = t > 10.2;
  it.hips = hips;
  it.girth = mix(0.25, 1, rise);
  it.chest = add(hips, 0, 0.17 - bow * 0.03, bow * 0.08);
  it.head = add(hips, 0, 0.4 - bow * 0.2, 0.02 + bow * 0.24);
  it.face = [0, -bow * 0.7, 1];
  it.gaze = t < 9.3 ? [Math.sin(t * 7) * 0.6, 0, 1] : [0, 0, 1];
  const flop = Math.sin(t * 6.5) * 0.02 + (landed ? 0 : (t > 9.6 ? -0.12 : 0));
  it.ears = [
    [-0.08 - flop * 0.5, 0.38 - bow * 0.16, -0.03 + bow * 0.3],
    [0.09 + flop, 0.36 - bow * 0.18, -0.03 + bow * 0.3],
  ];
  const wave = t > 12 && t < 12.4 ? Math.sin(t * 24) * 0.05 : 0;
  it.hands = landed
    ? [
        add(it.chest, -0.24 - 0.08 * (1 - bow), 0.02 + 0.2 * (1 - bow), 0.06),
        add(it.chest, 0.24 - bow * 0.2 + wave, 0.02 + (1 - bow) * 0.2, 0.08 + bow * 0.08),
      ]
    : [
        [HAT[0] - 0.13, HAT[1] - 0.14 + 0.17 * Math.min(1, rise * 2), HAT[2] + 0.14],
        [HAT[0] + 0.13, HAT[1] - 0.14 + 0.17 * Math.min(1, rise * 2), HAT[2] + 0.14],
      ];
  if (t > 9.6 && !landed) it.hands = [add(it.chest, -0.24, 0.16, 0), add(it.chest, 0.24, 0.16, 0)];
  const tuck = landed ? 0 : 1;
  it.feet = [
    add(hips, -0.08, landed ? FLOOR + 0.035 - hips[1] + jump : -0.18 * tuck, 0.07),
    add(hips, 0.08, landed ? FLOOR + 0.035 - hips[1] + jump : -0.18 * tuck, 0.07),
  ];
  return it;
}

/** Everyone's pose at a beat of the act. */
export function castAt(t: number): Cast {
  const knock =
    t > 1.5 && t < 2.3 ? Math.sin(t * 21) * 0.05
    : t > 2.6 && t < 4.4 ? -0.1 + Math.sin(t * 27) * 0.02
    : t > 4.4 && t < 5.2 ? Math.sin((t - 4.4) * 22) * 0.16 * Math.exp((4.4 - t) * 5)
    : t > 7 && t < 9.4 ? Math.sin(t * 17) * 0.06 * Math.max(0, Math.sin(t * 2.6))
    : 0;
  const gulp = t > 7.9 && t < 8.4 ? Math.sin(((t - 7.9) / 0.5) * TAU) * 0.14 : 0;
  return { magician: magicianAt(t), rabbit: rabbitAt(t), hat: { lean: knock, squash: gulp } };
}

const blend = (a: Figure, b: Figure, t: number): Figure => ({
  scale: Math.max(a.scale, b.scale),
  hips: mix3(a.hips, b.hips, t),
  chest: mix3(a.chest, b.chest, t),
  head: mix3(a.head, b.head, t),
  face: mix3(a.face, b.face, t),
  gaze: mix3(a.gaze, b.gaze, t),
  hands: [mix3(a.hands[0], b.hands[0], t), mix3(a.hands[1], b.hands[1], t)],
  feet: [mix3(a.feet[0], b.feet[0], t), mix3(a.feet[1], b.feet[1], t)],
  nose: mix3(a.nose, b.nose, t),
  ears: [mix3(a.ears[0], b.ears[0], t), mix3(a.ears[1], b.ears[1], t)],
  wide: mix(a.wide, b.wide, t),
  mouth: mix(a.mouth, b.mouth, t),
  girth: mix(a.girth, b.girth, t),
  tucked: a.tucked && t < 0.1,
});

/** What the performer is up to behind a shut curtain. */
export interface Offstage {
  /** How far they have left their place in the show for the gap, from 0 to 1. */
  readonly away: number;
  /** How far the nose or the ears are out. */
  readonly poke: number;
  /** How far the face has followed it out. */
  readonly peer: number;
  /** Where along the curtain they stand, and the height of what they poke out. */
  readonly x: number;
  readonly y: number;
  /** Where they look when somebody peeks, and how startled they are. */
  readonly gaze: V3;
  readonly fright: number;
  /** How far they lean on the velvet, to bulge it. */
  readonly press: number;
}

/** A performer behind the gap: a nose or two ears find a way out, then the face follows. */
function lurking(figure: Figure, off: Offstage, time: number, rabbit: boolean): Figure {
  const { poke, peer, press, fright, gaze } = off;
  const it = standing(off.x, -0.72 + 0.1 * poke + 0.2 * press, time);
  const sniff = Math.sin(time * 15) * 0.012 * Math.max(0, Math.sin(time * 2.1)) * poke;
  const sway = Math.sin(time * 3.1) * 0.025 * poke;
  const height = off.y + (rabbit ? mix(-0.24, 0, peer) : 0.02) + peer * 0.05 + fright * 0.04;
  const crouch = Math.max(0, it.head[1] - height);
  it.head = [off.x + sway * 0.6, height, mix(it.head[2] + 0.04 + press * 0.16, 0.0, peer)];
  if (!rabbit) it.head[2] = Math.max(it.head[2], mix(-0.68, -0.42, poke));
  it.chest[1] -= crouch * 0.75;
  it.hips[1] -= crouch * 0.4;
  it.chest[2] += press * 0.12 + peer * 0.3;
  it.gaze = gaze;
  it.face = mix3([sway * 2, -0.02 + sniff * 3, 1], gaze, 0.55 * fright + 0.25 * peer);
  it.wide = Math.max(it.wide * (1 - fright), 1 + fright * 0.45);
  if (it.wide > 1 && fright < 0.1 && Math.sin(time * 1.9) > 0.97) it.wide = 0.05;
  it.mouth = fright;
  if (rabbit) {
    it.ears = [
      [-0.06 + sway, 0.33 - poke * 0.05 * (1 - peer), 0.58 * poke * (1 - peer * 0.9)],
      [0.08 - sway, 0.3 + sniff * 2, 0.64 * poke * (1 - peer * 0.8)],
    ];
  } else {
    const out = 0.26 - press * 0.1 + poke * mix(0.3, 0.06, peer);
    it.nose = [it.face[0] * out + sniff * 0.6, 0.02 + it.face[1] * out + sniff, out];
  }
  // Gloves hold the velvet back on either side of a face
  const grip = Math.max(peer, 0);
  const raise = 0.42 * fright + 0.12 * press;
  const beat = Math.sin(time * 5) * 0.06 * press;
  it.hands = [
    mix3(
      add(it.chest, -0.26, raise - 0.05, 0.1 - press * 0.06),
      [off.x - 0.24, height - 0.17, 0.02],
      grip,
    ),
    mix3(
      add(it.chest, 0.26, raise - 0.05 + beat, 0.1 - press * 0.06),
      [off.x + 0.24, height - 0.13, 0.02],
      grip,
    ),
  ];
  return blend(figure, it, off.away);
}

/** The pose at a beat of the act, with whoever has the stage slipping off to the gap. */
export function castOff(beat: number, off: Offstage, clock: number): Cast {
  const cast = castAt(beat);
  if (off.away <= 0) return cast;
  if (beat < SWAP) return { ...cast, magician: lurking(cast.magician, off, clock, false) };
  return { ...cast, rabbit: lurking(cast.rabbit, off, clock, true) };
}
