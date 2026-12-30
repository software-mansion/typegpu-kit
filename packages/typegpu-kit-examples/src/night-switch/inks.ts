// The two inks: one pair on screen at a time, which drifts from day through dusk to night

import { passes, type Frame, type Scope, type Surface, type targets } from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Mechanism } from './mechanism.ts';

type Pair = readonly [paper: string, ink: string];
interface Set {
  readonly day: Pair;
  readonly dusk: Pair;
  readonly night: Pair;
}

const SETS = {
  poster: {
    day: ['#f6ecd6', '#1d2a55'],
    dusk: ['#ffb08a', '#41204f'],
    night: ['#ffe9a6', '#0f1638'],
  },
  newsprint: {
    day: ['#f1efe8', '#1b1a1a'],
    dusk: ['#dcd6cc', '#1b1a1a'],
    night: ['#f1efe8', '#121212'],
  },
  blueprint: {
    day: ['#eaf2fb', '#1a49b8'],
    dusk: ['#ffd9d2', '#3a3f9e'],
    night: ['#dcebff', '#0a2a80'],
  },
  handheld: {
    day: ['#cfd98a', '#2c4a2f'],
    dusk: ['#c9c069', '#33422b'],
    night: ['#b9cf6a', '#14281d'],
  },
  amber: {
    day: ['#ffc65a', '#3a1c05'],
    dusk: ['#ff9d3c', '#2e1204'],
    night: ['#ffb000', '#140a02'],
  },
} as const satisfies Readonly<Record<string, Set>>;

export type InkName = keyof typeof SETS;
export const INKS = Object.keys(SETS) as InkName[];

const parse = (hex: string) =>
  [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16) / 255) as [number, number, number];

const Inks = d.struct({ paper: d.vec3f, ink: d.vec3f });

export function createInks(
  root: Scope,
  surface: Surface,
  source: targets.Target<{ format: 'r8unorm'; sampled: true }>,
) {
  const pair = root.createUniform(Inks);
  let chosen: Set = SETS.poster;
  /** 0 by day and 1 by night, as far as the last wave has turned the colours. */
  let night = 0;

  const print = passes.create(root, { color: surface, shared: [source], label: 'inks' });
  print.add(
    passes.drawing({
      ...passes.fullScreen,
      pixelOf: (corner) => {
        'use gpu';
        const paper = std.textureLoad(source.$, d.vec2i(corner.position.xy), 0).x;
        return d.vec4f(std.mix(pair.$.ink, pair.$.paper, paper), 1);
      },
    }),
  );

  const blend = (which: 0 | 1, dusk: number) => {
    const [a, b, c] = [chosen.day, chosen.night, chosen.dusk].map((each) => parse(each[which]));
    return d.vec3f(
      ...([0, 1, 2].map((i) => {
        const calm = a![i]! + (b![i]! - a![i]!) * night;
        return calm + (c![i]! - calm) * dusk;
      }) as [number, number, number]),
    );
  };

  return {
    choose(name: InkName) {
      chosen = SETS[name];
    },
    write(mechanism: Mechanism) {
      const last = mechanism.waves.at(-1);
      const target = mechanism.night;
      const turned = last ? Math.min(1, last.age / 1.1) : 1;
      night = target ? turned : 1 - turned;
      const middle = 1 - Math.abs(mechanism.place * 2 - 1);
      const dusk = Math.min(1, middle * 1.35) ** 1.3;
      pair.write({ paper: blend(0, dusk), ink: blend(1, dusk) });
    },
    record: (frame: Frame) => print.record(frame),
  };
}
