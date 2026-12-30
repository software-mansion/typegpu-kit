import { clock, passes, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createVoice } from './audio.ts';
import { createCat } from './cat.ts';
import { createCursor } from './cursor.ts';
import { createGame } from './game.ts';
import { createGlyphs } from './glyphs.ts';
import { layOut, TEXELS, type Layout } from './layout.ts';
import { createMatcher } from './matcher.ts';
import { createPage } from './page.ts';
import { createPrint } from './print.ts';
import { createShow } from './show.ts';
import { createSource } from './source.ts';
import { BUTTON, placeAt, SQUARES } from './squares.ts';
import { createStage } from './stage.ts';
import { createWords } from './words.ts';

/** Seconds without a touch until the show goes on. */
const PATIENCE = 14;
/** Seconds of it that are left once the pointer leaves. */
const GONE = 3;
/** Where we look from, and how far the pointer moves us, in board units. */
const EYE = { y: 0.25, z: 5.2, sway: 0.5 };

export interface SceneOptions {
  readonly font: text.Baked;
}

/** A picture challenge whose cat will not be selected, drawn in characters matched by shape. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { detail: 22, weight: 0.03, edges: 2, contrast: 1.4, sound: true };
  let layout: Layout = layOut(surface, values.detail);
  const stage = createStage(root);
  const font = text.font(root, options.font);
  const glyphs = createGlyphs(root, font, options.font, TEXELS.across / TEXELS.down);
  const cat = createCat(root);
  const source = createSource(root, stage, cat, {
    get width() {
      return layout.source.width;
    },
    get height() {
      return layout.source.height;
    },
  });
  const matcher = createMatcher(root, stage.board, glyphs, source.inks);
  const words = createWords(root, font);
  const picture = passes.create(root, {
    label: 'picture',
    color: surface,
    shared: [source.front, source.inks],
  });
  picture.add(
    createPage(root, stage, cat, source),
    words.drawing,
    createPrint(root, stage, { glyphs, matcher, source }),
  );
  await root.compile();

  const voice = createVoice();
  /** Seconds since the last touch, and whether the show has the stage, which plays in silence. */
  let quiet = PATIENCE;
  let alone = true;
  const cursor = createCursor(() => layout);
  const game = createGame(
    () => layout,
    (sound) => {
      if (sound === 'slap' && (alone || game.hand)) {
        // A hand of the visitor's own loses a drawn one
        if (!alone) Object.assign(cursor, game.hand, { turn: 0 });
        cursor.fling();
      }
      if (!alone) voice.play(sound);
    },
  );
  const show = createShow(game, cursor, () => layout);

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      detail: { label: 'characters a square', min: 12, max: 48, step: 1 },
      weight: { label: 'stroke weight', min: -0.02, max: 0.08, step: 0.005 },
      edges: { label: 'edge contrast', min: 1, max: 5, step: 0.1 },
      contrast: { label: 'shape contrast', min: 1, max: 4, step: 0.1 },
      sound: {},
    },
    write(key) {
      if (key === undefined || key === 'weight') glyphs.setWeight(values.weight);
      voice.set(values.sound);
      matcher.settings.write({ edges: values.edges, contrast: values.contrast, hold: 0.012 });
    },
  };

  /** Whether the last touch was a tap or a drag, not a pointer passing over. */
  let tapped = false;
  const touch = () => {
    quiet = 0;
    if (!alone) return;
    alone = false;
    game.rig.poise(false);
    cursor.flung = false;
    game.again();
  };
  const onBoard = (x: number, y: number) => {
    const { centre, pitch } = layout.board;
    return [
      (x * surface.width - centre.x) / pitch,
      (centre.y - y * surface.height) / pitch,
    ] as const;
  };
  const pointing: Pointing = {
    move(x, y) {
      const at = onBoard(x, y);
      // A pointer that only passes by leaves the show alone
      if (alone && placeAt(layout, ...at) === undefined) return;
      touch();
      tapped = false;
      game.point(...at);
    },
    press(x, y) {
      voice.start();
      touch();
      tapped = true;
      game.press(...onBoard(x, y));
    },
    drag(x, y, start) {
      if (start) voice.start();
      touch();
      tapped = true;
      game.point(...onBoard(x, y));
    },
    // Some browsers let sound start only as the finger lifts
    end: voice.start,
    leave() {
      // Hosts report this after every tap too, when a cat may want to fall asleep
      if (!tapped) quiet = Math.max(quiet, PATIENCE - GONE);
      game.leave();
    },
  };

  const eye = d.vec3f(0, EYE.y, EYE.z);
  let laid = { width: 0, height: 0, detail: 0 };
  const shutters = Array.from({ length: SQUARES }, () => d.vec4f());

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const { width, height } = surface;
      const { detail } = values;
      if (laid.width !== width || laid.height !== height || laid.detail !== detail) {
        laid = { width, height, detail };
        layout = layOut(surface, detail);
        stage.board.write(layout.board);
        // The button may have moved from under it
        if (game.cat === BUTTON) {
          if (alone) show.restart();
          else game.again();
        }
      }

      quiet += frame.dt;
      if (!alone && quiet > PATIENCE) {
        alone = true;
        show.restart();
      }
      if (alone) show.update(frame.dt);
      cursor.update(frame.dt);
      if (alone || !(game.asleep || game.caught)) voice.hush();
      const toward = alone && !cursor.flung ? cursor : (game.hand ?? { x: 0, y: 0 });
      const ease = clock.ease(frame.dt, 2.5);
      eye.x += (Math.max(-1.5, Math.min(1.5, toward.x)) * EYE.sway - eye.x) * ease;
      eye.y += (EYE.y + Math.max(-1.5, Math.min(1.5, toward.y)) * EYE.sway * 0.4 - eye.y) * ease;
      game.update(frame.dt, eye, alone ? show.look : game.hand, alone);
      words.update(frame.dt, layout, game);

      cat.body.write(game.rig.body);
      shutters.forEach((shutter, i) => {
        shutter.x = game.shutters[i]!;
        shutter.y = game.greens[i]!;
      });
      stage.state.write({
        eye,
        pushed: game.pushed,
        verified: game.verified,
        cursor: d.vec4f(cursor.x, cursor.y, cursor.down, alone || cursor.flung ? 1 : 0),
        turn: d.vec2f(Math.cos(cursor.turn), Math.sin(cursor.turn)),
        robot: game.robot,
        shutters,
      });

      source.pass.record(frame);
      const matching = frame.encoder.beginComputePass();
      matcher.prepare(matching, layout.board.cells[0]!, layout.board.cells[1]!);
      matching.end();
      picture.record(frame);
    },

    destroy: voice.destroy,
  };
}
