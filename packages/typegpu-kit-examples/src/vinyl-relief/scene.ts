import { cameras, passes, targets, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createNeedle } from './audio.ts';
import { createDeck } from './deck.ts';
import { createLand } from './land.ts';
import { createNotes } from './notes.ts';
import { createRig } from './rig.ts';
import { createSheet } from './sheet.ts';
import { EIGHTHS, TURN_SECONDS } from './score.ts';
import { createShots, FALL, type Shot } from './shots.ts';
import { createStage, LABEL, OUTER, risenAt, shownAt } from './stage.ts';
import { createStrip } from './strip.ts';
import { createSun } from './sun.ts';
import { createTown } from './town.ts';

const SAMPLES = 4;
/** Radius a hand can still hold the record at, and the most it turns it in one move, in turns. */
const HOLD = { reach: 1.25, most: 0.12 };
/** Turns a stroke across the whole picture gives where the pointer misses the record. */
const SWIPE = 0.35;
/** Turns into the side where the show's fall starts, to land on the kick of the second bar. */
const CUE = (8.5 - (FALL / TURN_SECONDS) * EIGHTHS) / EIGHTHS;
/** Pixels a side the dots are sized for, and the least of it, in points. */
const PICTURE = { side: 800, least: 500 };

export interface SceneOptions {
  readonly font: text.Baked;
}

/** A 1-bit record whose grooves are the mountains of its tune, and a needle that walks them. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const screen = targets.create(root, surface, {
    color: { format: surface.format, samples: SAMPLES },
    depth: { format: 'depth24plus', samples: SAMPLES },
  });
  const stage = createStage(root);
  const font = text.font(root, options.font);
  const shots = createShots(root, surface);
  const land = createLand(root, stage);
  const town = createTown(root, stage, land);
  const rig = createRig(root, stage);
  const notes = createNotes(root, stage);
  const sun = createSun(root, stage, font);
  const sheet = createSheet(root, stage, font);
  const strip = createStrip(root, stage, land, font);

  const scene = passes.create(root, {
    color: screen.color,
    resolve: surface,
    depth: screen.depth,
    camera: shots.view,
  });
  scene.add(
    land.relief,
    ...town,
    sun.dome,
    land.edge,
    ...rig.drawings,
    notes,
    ...sheet.drawings,
    ...strip.drawings,
    sun.print,
  );
  await root.compile();

  const deck = createDeck();
  const needle = createNeedle();
  const values = { speed: 1, relief: 1, dots: 6.5, view: 'auto' as Shot, sound: true };
  const settings: Settings<typeof values> = {
    values,
    knobs: {
      speed: { min: 0, max: 4, step: 0.05 },
      relief: { min: 0.2, max: 2, step: 0.05 },
      dots: { label: 'dot spacing', min: 3, max: 20, step: 0.5 },
      view: { options: ['auto', 'record', 'country'] },
      sound: {},
    },
  };

  const ray = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const hit = [0, 0, 0];
  /** The point of the record under the pointer, seen from above, or none above the horizon. */
  const under = (x: number, y: number) => {
    shots.view.rayAt(x, y, ray);
    if (cameras.hitHeight(ray, 0.02, hit, { grazing: 0.02 }) === undefined) return undefined;
    const r = Math.hypot(hit[0]!, hit[2]!);
    return { r, angle: Math.atan2(hit[2]!, hit[0]!) };
  };
  /** The angle of the record under the pointer, or none where it misses the record. */
  const held = (x: number, y: number) => {
    const at = under(x, y);
    return at && at.r < HOLD.reach && at.r > 0.05 ? at.angle : undefined;
  };
  let last: { x: number; y: number } | undefined;
  /** The hand has moved, so it holds the record: a tap leaves it turning. */
  let gripped = false;
  /** Someone asked for the show with its sound, by a tap on the label, and it waits for its cue. */
  let performing = false;
  let waiting = false;

  const pointing: Pointing = {
    press(x, y) {
      shots.touch();
      performing = waiting = false;
      const at = under(x, y);
      if (shots.country < 0.3 && at && at.r < LABEL) {
        values.view = 'auto';
        performing = waiting = true;
        deck.restart();
        shots.replay();
      } else if (shots.country < 0.3 && at && at.r > LABEL + 0.05 && at.r < OUTER) deck.seek(at.r);
      else {
        values.view = 'auto';
        shots.flip();
      }
      needle.start(deck.played);
    },
    drag(x, y, start) {
      if (start) {
        needle.start(deck.played);
        gripped = false;
      } else if (last) {
        shots.touch();
        performing = waiting = false;
        if (!gripped) deck.grab();
        gripped = true;
        let turns = (x - last.x) * -SWIPE;
        // Both by the view of now, as the camera moves while a hand drags
        const [from, to] = [held(last.x, last.y), held(x, y)];
        if (from !== undefined && to !== undefined) {
          turns = (to - from) / (Math.PI * 2);
          turns -= Math.round(turns);
        }
        deck.move(Math.max(-HOLD.most, Math.min(HOLD.most, turns)));
      }
      last = { x, y };
    },
    end() {
      // Some browsers let sound start only as the finger lifts
      needle.start(deck.played);
      if (gripped) {
        shots.touch();
        deck.release();
      }
      gripped = false;
      last = undefined;
    },
    zoom(by) {
      shots.touch();
      values.view = 'auto';
      shots.fly(by);
    },
  };

  let shape = 0;
  let baked = false;

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const { width, height, pixelRatio } = surface;
      if (width / height !== shape) {
        shape = width / height;
        const { title, strip: skyline } = shots.fit(shape);
        sheet.set(title.left, title.top, title.em);
        strip.set(skyline.left, skyline.bottom, skyline.width, skyline.tall);
      }
      deck.update(frame.dt, values.speed);
      if (waiting && deck.played >= CUE) {
        waiting = false;
        shots.fall();
      }
      const relief = land.height * values.relief;
      const { pose, kick, strain } = deck;
      const tipNow = () => deck.needle(relief * shownAt(risenAt(0, shots.country)));
      const scratch = shots.update(frame.dt, values.view, tipNow(), {
        kick,
        lean: pose.lean,
        strain,
      });
      // Nobody asked for a scratch in the middle of the music, but for the show
      if (scratch && (performing || !needle.started)) deck.scratch();
      if (scratch) performing = false;
      const tip = tipNow();
      needle.follow(deck.played, deck.pace, values.sound);

      stage.write({
        spun: deck.played % 1,
        relief,
        country: shots.country,
        spacing:
          values.dots *
          (Math.max(Math.min(width, height), PICTURE.least * pixelRatio) / PICTURE.side),
        strain,
        played: deck.played,
        needle: d.vec3f(...tip),
        struck: deck.struck,
        waves: deck.waves,
      });
      rig.update(frame.dt, tip, pose);
      strip.show(deck.played);

      if (!baked) land.baking.record(frame.encoder);
      baked = true;
      scene.record(frame);
    },

    destroy: needle.destroy,
  };
}
