import { expect, it } from 'vitest';
import { createCall } from '../src/ascii-call/call.ts';
import { BO, CAST, GERDA, GRUMBLE, MUTTER, OLIVE, SOL, YOU } from '../src/ascii-call/cast.ts';
import { createScript, SCRIPTED } from '../src/ascii-call/script.ts';

const STEP = 1 / 60;
const ahead = () => [0, 0] as const;

const calling = () => createCall({}, () => 0.5);

const run = (call: ReturnType<typeof calling>, seconds: number, each?: () => void) => {
  for (let t = 0; t < seconds; t += STEP) {
    each?.();
    call.update(STEP, ahead);
  }
};

it('blows a late member away late, and puts everyone back', () => {
  const call = calling();
  call.blow(SOL, [0, 0]);
  run(call, CAST[SOL]!.late - 0.1);
  expect(call.people[SOL]!.blown).toBe(-1);
  run(call, 1);
  expect(call.people[SOL]!.blown).toBeGreaterThan(0.8);
  run(call, 3);
  expect(call.people[SOL]!.blown).toBe(-1);
  expect(call.people[SOL]!.formed).toBeGreaterThan(2);
});

it('leaves what a muted member mumbled on its body until its first words cover it', () => {
  const call = calling();
  const mumbled = call.people[BO]!.line;
  call.mute(BO, false);
  call.say(BO, 'ROAR!');
  expect(call.people[BO]).toMatchObject({ before: mumbled, wasMuted: true, line: 'ROAR!' });
});

it('starts each round with only Bo on mute, whatever the viewer did', () => {
  const call = calling();
  const script = createScript(call, () => BO);
  call.mute(GERDA, true);
  call.mute(OLIVE, true);
  call.mute(BO, false);
  script.restart();
  run(call, 2, () => script.update(STEP));
  expect(CAST.filter((_, who) => call.people[who]!.muted)).toEqual([CAST[BO]]);
  expect(call.people[GERDA]!.line).toBe('CAN YOU SEE ME?');
});

it('says nothing that was not laid out for the matcher', () => {
  const known = new Set([GRUMBLE, MUTTER, ...SCRIPTED, ...CAST.flatMap(({ replies }) => replies)]);
  const call = calling();
  const script = createScript(call, () => BO);
  run(call, 26, () => {
    script.update(STEP);
    for (const { line, before } of call.people) {
      expect(known).toContain(line);
      expect(known).toContain(before);
    }
  });
});

it('keeps to one muted talker for a round, whatever becomes of a camera', () => {
  const call = calling();
  let live = true;
  const script = createScript(call, () => (live ? YOU : BO));
  const heard: string[] = [];
  run(call, 7, () => {
    if (call.time > 3.5) live = false;
    script.update(STEP);
    heard.push(...call.people.filter(({ since }) => since === 0).map(({ line }) => line));
  });
  expect(heard).toEqual(['CAN YOU SEE ME?', 'HEY, YOU ARE ON MUTE', GRUMBLE, 'ROAR!']);
  expect(call.people[YOU]!.line).toBe('ROAR!');
});
