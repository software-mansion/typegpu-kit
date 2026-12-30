import { clock, passes, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createSound } from './audio.ts';
import { createPage } from './bodies.ts';
import { ANSWER, BOX, CHIPS, createChat, GO } from './chat.ts';
import { createLetters, createRows, LETTERS } from './letters.ts';
import { createMatching } from './matching.ts';
import { createShapes } from './shapes.ts';
import { createSource } from './source.ts';
import { createStory } from './story.ts';
import { createSwim, type Lead } from './swim.ts';
import { TOPICS } from './words.ts';

/** The longest a frame counts for, in seconds. */
const LONGEST = 1 / 30;
/** Seconds the pointer leads the creature after it last moved. */
const LEADS = 3.5;

export interface SceneOptions {
  /** Inter, as `text.read` returns it. */
  readonly font: text.Baked;
  /** The question it opens with, by its place in the chips. Default 0, the jellyfish. */
  readonly topic?: number;
}

/**
 * A chat whose answer turns into what it describes: its letters let go of their lines and gather
 * into a creature, each in the cell its shape fits best, and pour back into their bubble.
 */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = {
    /** How much a letter's shape counts, against keeping the words of the answer together. */
    shape: 1.6,
    words: 0.8,
    /** How far edges are sharpened before letters are compared with them. */
    contrast: 1.2,
    pace: 1,
    sound: true,
  };
  const font = text.font(root, options.font);
  const rows = createRows(root);
  const chat = createChat(root, surface, rows, font);
  const { scale } = rows;
  const fitted = scale.buffer.as('readonly');
  const source = createSource(root, rows.stance, fitted);
  const matching = createMatching(root, {
    picture: source.picture.output,
    scale,
    shapes: createShapes(root, options.font),
    letters: rows.letters.as('readonly'),
    flights: rows.flights.as('readonly'),
    capacity: LETTERS,
    placeOf: rows.placeOf,
    em: () => {
      'use gpu';
      return rows.pose.$.em;
    },
  });
  const cells = matching.cells.buffer.as('readonly');
  const letters = createLetters(root, rows, {
    font,
    bodies: chat.bodies,
    cells,
    places: matching.places.buffer.as('readonly'),
  });
  const page = createPage(root, {
    bodies: chat.bodies,
    tale: letters.tale,
    pose: rows.pose,
    stance: rows.stance,
    scale: fitted,
    palette: letters.palette,
    cells,
  });
  const picture = passes.create(root, { color: surface, label: 'talking type' });
  picture.add(...page.drawings, letters.drawing);
  const sound = createSound();
  await root.compile();

  const swim = createSwim(chat, rows.stance, rows.pose);
  /** The accent of the bubbles, which eases from one creature's to the next's. */
  const glow = d.vec4f(...TOPICS[options.topic ?? 0]!.inks.mid, 1);
  const story = createStory(chat, options.topic ?? 0, (topic) => {
    const { kind, scale: initial, inks } = TOPICS[topic]!;
    letters.palette.write(inks);
    scale.write(initial);
    matching.order.write(chat.sequence);
    swim.wait(kind);
  });

  let now = 0;
  let frames = 0;
  const lead: Lead = { at: undefined, still: false };
  let led = -Infinity;
  let touch = 0;
  let parting = false;
  let pointer: [number, number] = [0, 0];
  let blow = 0;
  let whole = 1;
  let bumping = false;

  const at = (x: number, y: number): [number, number] => [x * surface.width, y * surface.height];
  const within = (index: number, [x, y]: readonly [number, number]) => {
    const { rest, half, shown } = chat.things[index]!;
    return shown > 0.5 && Math.abs(x - rest[0]) < half[0] && Math.abs(y - rest[1]) < half[1];
  };
  const wake = () => {
    story.touch();
    if (values.sound) sound.wake();
  };
  const pointing: Pointing = {
    move(x, y) {
      pointer = at(x, y);
      lead.at = pointer;
      led = now;
      story.touch();
    },
    leave() {
      led = -Infinity;
    },
    press(x, y) {
      wake();
      pointer = at(x, y);
      const chip = TOPICS.findIndex((_, i) => within(CHIPS + i, pointer));
      if (chip >= 0) {
        chat.things[CHIPS + chip]!.pace[1] += 260 * chat.unit;
        story.ask(chip);
        sound.tick();
      } else if (within(GO, pointer) || within(BOX, pointer)) {
        story.ask((story.topic + 1) % TOPICS.length);
      } else if (story.out && swim.holds(...pointer)) {
        blow = 1;
        sound.scatter();
      } else if (within(ANSWER, pointer)) {
        story.call();
      }
    },
    drag(x, y, start) {
      if (start) wake();
      pointer = at(x, y);
      if (start) parting = story.out && swim.holds(...pointer);
      lead.at = pointer;
      led = now;
      story.touch();
    },
    end() {
      parting = false;
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      shape: { label: 'fit by shape', min: 0, max: 4, step: 0.05 },
      words: { label: 'keep words', min: 0, max: 3, step: 0.05 },
      contrast: { label: 'edge contrast', min: 0, max: 3, step: 0.05 },
      pace: { min: 0.2, max: 2, step: 0.05 },
      sound: {},
    },
    actions: {
      scatter() {
        if (!story.out) return;
        pointer = [...swim.at];
        blow = 1.2;
      },
      'call it back': () => story.call(),
    },
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, LONGEST);
      now += dt;
      const first = frames === 0;
      const resized = chat.fit(story.topic);
      if (resized) story.refit(first);
      const letting = story.update(now);
      const { freed, called, length } = story;

      if (now - led > LEADS && !parting) lead.at = undefined;
      lead.still = parting;
      const out = now > called ? 0 : now - freed;
      const bumped = swim.update(dt, out, [surface.width, surface.height], lead, values.pace);
      if (values.sound) {
        if (bumped > 0.05 && !bumping) sound.bump();
        if (letting) sound.release();
      }
      bumping = bumped > 0.02;
      touch += ((parting ? 1 : 0) - touch) * clock.ease(dt, 10);

      const accent = TOPICS[story.asked]!.inks.mid;
      const eased = clock.ease(dt, 9);
      glow.x += (accent[0] - glow.x) * eased;
      glow.y += (accent[1] - glow.y) * eased;
      glow.z += (accent[2] - glow.z) * eased;
      chat.update(dt, glow);
      letters.tale.write({
        now,
        dt,
        freed,
        called,
        unit: chat.unit,
        jump: resized ? 1 : 0,
        present: story.present,
        whole,
        touch,
        pointer: d.vec2f(...pointer),
        burst: d.vec2f(...pointer),
        blow,
      });
      whole = blow > 0 ? 0.1 : whole + (1 - whole) * clock.ease(dt, 1.6);
      blow = 0;
      matching.rule.write({
        frame: frames++,
        length: length.characters,
        wanted: length.letters,
        shape: values.shape,
        words: values.words,
        contrast: values.contrast,
        dt,
      });

      source.record(frame);
      const compute = frame.encoder.beginComputePass();
      matching.look(compute);
      if (letting) matching.compose(compute);
      if (story.out) matching.trade(compute);
      letters.fly(compute);
      compute.end();
      picture.record(frame);
    },

    destroy() {
      sound.destroy();
    },
  };
}
