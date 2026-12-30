import { castAt, standing, SWAP, type Cast, type Figure } from './act.ts';
import { add, mix, mix3, type V3 } from './math.ts';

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
  /** How far both gloves have seized the velvet somebody pulls aside, and where, in the world. */
  readonly seize: number;
  readonly held: V3;
  /** How far they lean on the velvet, to bulge it. */
  readonly press: number;
  /** How far a glove is up in a sheepish wave, once the velvet is down. */
  readonly wave: number;
}

/** How far back the table is moved while its hat is not wanted. */
const ASIDE = 0.42;
/** Beats at which the paws have stretched the magician's nose. */
const STRETCHED = { from: 6.05, until: 7.35 };

/** Whether a pause at `beat` leaves the magician with his nose stretched. */
export const isStretched = (beat: number) => beat > STRETCHED.from && beat < STRETCHED.until;

/** A performer behind the gap: a nose or two ears find a way out, then the face follows. */
function lurking(
  figure: Figure,
  off: Offstage,
  time: number,
  rabbit: boolean,
  stretched: boolean,
): Figure {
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
  it.wide = Math.max(it.wide * (1 - fright), 1 + fright * 0.6);
  if (it.wide > 1 && fright < 0.1 && Math.sin(time * 1.9) > 0.97) it.wide = 0.05;
  it.mouth = fright;
  if (rabbit) {
    it.ears = [
      [-0.06 + sway, 0.33 - poke * 0.05 * (1 - peer), 0.58 * poke * (1 - peer * 0.9)],
      [0.08 - sway, 0.3 + sniff * 2, 0.64 * poke * (1 - peer * 0.8)],
    ];
  } else {
    const out =
      0.26 - press * 0.1 + poke * mix(stretched ? 0.56 : 0.3, stretched ? 0.4 : 0.06, peer);
    const droop = stretched ? poke * (0.13 + Math.sin(time * 9) * 0.02) : 0;
    it.nose = [it.face[0] * out + sniff * 0.6, 0.02 + it.face[1] * out + sniff - droop, out];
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
  if (off.wave > 0.01) {
    const wag = Math.sin(time * 13) * 0.07;
    const up = add(it.chest, 0.27 + wag, 0.3 - Math.abs(wag) * 0.4, 0.12);
    it.hands = [
      mix3(it.hands[0], add(it.chest, -0.1, -0.08, 0.17), off.wave),
      mix3(it.hands[1], up, off.wave),
    ];
  }
  if (off.seize > 0.01) {
    const { held } = off;
    // They haul at its edge, one glove above the other, on whichever side it is pulled to
    const way = Math.sign(held[0] - off.x) || 1;
    const heave = Math.sin(time * 34) * 0.012;
    it.hands = [
      mix3(it.hands[0], add(held, way * (heave - 0.15), 0.075, 0.05), off.seize),
      mix3(it.hands[1], add(held, way * (heave - 0.12), -0.06, 0.06), off.seize),
    ];
    it.chest[2] += 0.18 * off.seize;
    it.head[2] += 0.12 * off.seize;
  }
  return blend(figure, it, off.away);
}

/** The pose at a beat of the act, with whoever has the stage slipping off to the gap. */
export function castOff(beat: number, off: Offstage, clock: number): Cast {
  const cast = castAt(beat);
  if (off.away <= 0) return cast;
  const back = ASIDE * off.away;
  if (beat < SWAP) {
    return {
      ...cast,
      back,
      magician: lurking(cast.magician, off, clock, false, isStretched(beat)),
    };
  }
  return { ...cast, back, rabbit: lurking(cast.rabbit, off, clock, true, false) };
}
