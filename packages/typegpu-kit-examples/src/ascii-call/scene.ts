import {
  passes,
  targets,
  text,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d, std } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { Glyph, measure, Shape } from './alphabet.ts';
import { createAudio } from './audio.ts';
import { createCall } from './call.ts';
import {
  BO,
  CAST,
  createLines,
  FERN,
  GERDA,
  GRUMBLE,
  mutedLine,
  MUTTER,
  PAGE,
  ROARS,
  SHARE,
  SHOUTS,
  YOU,
} from './cast.ts';
import { Pose } from './clay.ts';
import { createDesk } from './desk.ts';
import { intoBody, overPage } from './flights.ts';
import { layOut, type Rect } from './layout.ts';
import { createLean } from './lean.ts';
import { createMatcher } from './matcher.ts';
import { Page, placed, underPointer } from './page.ts';
import { createScript, SCRIPTED } from './script.ts';
import { createSeats, SCREEN, SCREEN_PAPER } from './seats.ts';
import { createShare } from './share.ts';
import { createSheet } from './sheet.ts';
import { createWords } from './words.ts';
import { createPortrait, createStage } from './stage.ts';
import { Cell, CELLS, Tiles } from './tiles.ts';
import { createWebcam } from './webcam.ts';

/** Seconds without a touch before the call goes back to its script. */
const IDLE = 5;
/** Seconds you are heard for once your camera is on, before your mic gets stuck. */
const GREETED = 2.7;
/** Seconds you are gone for after you leave. */
const AWAY = 2.6;
/** Seconds the opening has to itself, whatever a camera shows. */
const OPENED = 8;
/** How far letters stand out of their tiles, and how plain a cell must be to stay whole. */
const RELIEF = 0.35;
const PLAIN = 0.4;

export interface SceneOptions {
  /** The font of the glyphs and of the app. */
  readonly font: Baked;
  /** Draws when they blink. Default `Math.random`. */
  readonly random?: () => number;
}

/** A video call whose people are drawn in the letters of what they say. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const { random = Math.random } = options;
  const values = {
    size: 1,
    words: 1,
    edges: 1.6,
    source: 0,
    sound: true,
  };

  const lines = createLines();
  const replies = CAST.flatMap((member) => member.replies);
  for (const line of [GRUMBLE, MUTTER, SHARE, ...SCRIPTED, ...replies]) lines.place(line);
  const spelled = lines.seal();

  const measured = measure(options.font);
  const font = text.font(root, options.font);
  const glyphs = root.createReadonly(d.arrayOf(Glyph, measured.glyphs.length), measured.glyphs);
  const shapes = root.createReadonly(d.arrayOf(Shape, measured.shapes.length), measured.shapes);
  const letters = root.createReadonly(d.arrayOf(d.u32, spelled.length), spelled);
  const tiles = root.createUniform(Tiles);
  const cells = root.createMutable(d.arrayOf(Cell, CELLS));
  const poses = root.createUniform(d.arrayOf(Pose, CAST.length + 1));
  const page = root.createUniform(Page);
  const sampler = root.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const audio = root.add(createAudio());
  let [width, height] = [surface.width, surface.height];
  let layout = layOut(CAST.length, GERDA, width, height, surface.pixelRatio);
  const rects: Rect[] = layout.tiles.map((rect) => ({ ...rect }));

  /** Where a member's mouth is on the page, in pixels. */
  const mouthOf = (who: number) => seats.mouth(call, who, rects[who]!);
  const call = createCall(
    {
      under: (who) => {
        const { x, y, w, h } = rects[who]!;
        return [x + w * 0.3, y + h * 1.3];
      },
      word(who, word) {
        const { muted } = call.people[who]!;
        const { pitch, paper } = CAST[who]!;
        const shouted = !muted && SHOUTS.includes(word);
        if (!shouted) {
          audio.word(word, pitch, muted);
        } else if (ROARS.includes(word)) {
          audio.roar();
          call.jolt(1);
          CAST.forEach((_, i) => {
            // A frozen picture stays as it is
            if (i !== who && i !== FERN) call.blow(i, mouthOf(who));
          });
        } else {
          audio.honk();
          call.jolt(0.4);
        }
        if (shouted) words.clear();
        const long = words.widthOf(word);
        const flight = shouted
          ? overPage(mouthOf(who), rects[who]!, long, layout, [width, height])
          : intoBody(mouthOf(who), rects[who]!, long, call, who);
        const [body, side] = CAST[who]!.inks;
        const filmed = who === YOU && webcam.live;
        words.fly(
          word,
          {
            ...flight,
            who,
            color: filmed ? PAGE.type : [body.x, body.y, body.z],
            side: [side.x, side.y, side.z],
            rim: filmed ? SCREEN_PAPER : paper,
          },
          rects,
        );
      },
      mute(_, on) {
        audio.click(!on);
        // What was mumbled doesn't mix with what is said
        words.clear();
      },
    },
    random,
  );
  const script = createScript(call, () => (webcam.live ? YOU : BO));
  const seats = createSeats(tiles, poses, lines);

  const stage = createStage(root);
  const screen = targets.create(root, surface, {
    picture: { format: 'rgba8unorm', sampled: true },
  });
  const webcam = createWebcam(root, { who: YOU, poses, sampler });
  const reveals: ReturnType<ReturnType<typeof createPortrait>['onTile']>[] = [];
  CAST.forEach(({ sculpt, inks, air, paper }, who) => {
    const visible = () => who !== YOU || !webcam.live;
    const portrait = createPortrait({ who, sculpt, inks, poses, air });
    stage.pass.add(portrait.onStage(visible));
    const bare = () => visible() && seats.bareness(who) > 0;
    reveals.push(portrait.onTile({ page, paper, visible: bare }));
  });
  stage.pass.add(webcam.drawing);
  const matcher = createMatcher(root, { tiles, cells, shapes, letters, stage, sampler });

  const desk = createDesk(root, font, page);
  const words = createWords(root, { glyphs, advances: measured.advances, font, page, sampler });
  const canvas = passes.create(root, {
    color: screen.picture,
    clearColor: [...PAGE.back, 1],
    shared: [stage.ink, stage.form],
  });
  canvas.add(
    createSheet({ tiles, cells, glyphs, font, page, sampler, stage, count: () => seats.instances }),
    ...reveals,
    ...desk.drawings,
    words.drawing,
  );
  const share = passes.create(root, {
    color: stage.ink,
    outputs: stage.pass.outputs,
    shared: [screen.picture],
  });
  share.add(
    createShare({
      who: SCREEN,
      poses,
      picture: screen.picture,
      sampler,
      visible: () => call.sharable,
    }),
  );
  const final = passes.create(root, { color: surface, shared: [screen.picture] });
  final.add(
    passes.drawing({
      ...passes.fullScreen,
      label: 'to the screen',
      pixelOf: ({ position }) => {
        'use gpu';
        return d.vec4f(std.textureLoad(screen.picture.$, d.vec2u(position.xy), 0).rgb, 1);
      },
    }),
  );
  await root.compile();

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      size: { label: 'glyph size', min: 0.75, max: 2.5, step: 0.05 },
      words: { label: 'words over shapes', min: 0, max: 1, step: 0.05 },
      edges: { label: 'edge contrast', min: 1, max: 4, step: 0.1 },
      source: { label: 'source picture', min: 0, max: 1, step: 0.01 },
      sound: {},
    },
    write() {
      audio.on = values.sound;
      matcher.settings.write({
        edges: values.edges,
        words: values.words * 14,
        foreign: values.words * 1.6,
        hold: 0.12,
        split: PLAIN,
      });
    },
  };

  /** Seconds since your camera came on, until your mic is found to be stuck, or -1. */
  let greeting = -1;
  const lean = createLean();
  /** The pointer in pixels, whose tile it is over, and seconds since it did anything. */
  let pointer: { x: number; y: number } | undefined;
  let hovered = -1;
  let alone = IDLE;
  let idle = true;
  /** Seconds since the pointer moved. One that lies still is nobody's. */
  let rested = IDLE;
  const pointed = () => pointer !== undefined && rested < IDLE;
  /** Whose connection a drag is wrecking, and where it began. */
  let wrecked = { who: -1, from: 0 };

  const tileUnder = (x: number, y: number) => {
    const [u, v] = underPointer(lean.placing, x, y);
    return rects.findIndex((r) => u >= r.x && u < r.x + r.w && v >= r.y && v < r.y + r.h);
  };

  /** Where a member would look, as slopes across and down: the pointer, or whoever has the floor. */
  const watch = (who: number): readonly [number, number] => {
    const own = rects[who]!;
    const [x, y] = [own.x + own.w / 2, own.y + own.h * 0.4];
    const depth = Math.min(width, height) * 0.55;
    if (pointer && pointed() && hovered >= 0) {
      const at = underPointer(lean.placing, pointer.x, pointer.y);
      return [(at[0] - x) / depth, (at[1] - y) / depth];
    }
    // Whoever calls a mute out looks at him
    const { line, since } = call.people[GERDA]!;
    const told = since >= 0 ? [BO, YOU].find((muted) => line === mutedLine(muted)) : undefined;
    const watched = who === GERDA && told !== undefined ? told : call.speaker;
    const to = rects[watched];
    if (!to || watched === who || (call.hero === who && watched !== told)) return [0, 0];
    return [(to.x + to.w / 2 - x) / depth, (to.y + to.h * 0.4 - y) / depth];
  };

  const point = (x: number, y: number) => {
    pointer = { x: x * width, y: y * height };
    hovered = tileUnder(pointer.x, pointer.y);
    rested = 0;
    if (!idle) alone = 0;
  };

  /** Hands the call to whoever touches it. Looking on only turns heads, and the script goes on. */
  const take = (x: number, y: number) => {
    point(x, y);
    alone = 0;
    greeting = -1;
    if (!idle) return;
    idle = false;
    call.mic.stuck = false;
    // Nobody stays half formed once someone has the floor
    call.gather();
  };

  /** Switches a mic. One that comes back on has something to say, loudly if it was `stuck`. */
  const toggle = (who: number, stuck: number) => {
    const { muted } = call.people[who]!;
    call.mute(who, !muted);
    if (!muted) return;
    if (who === stuck) {
      const roar = CAST[who]!.replies.findIndex((line) => ROARS.some((r) => line.endsWith(r)));
      call.people[who]!.replied = Math.max(roar, 0);
      call.hero = who;
    }
    call.reply(who);
  };

  const act = {
    mute: (stuck: number) => toggle(YOU, stuck),
    share: () => (call.shared = !call.shared),
    grid: () => (call.hero = call.hero < 0 ? GERDA : -1),
    leave() {
      call.left = 0;
      call.jolt(0.3);
      audio.click(false);
      CAST.forEach((_, who) => who !== FERN && call.blow(who, [width, height]));
    },
  };

  const pointing: Pointing = {
    move: point,
    leave() {
      pointer = undefined;
      hovered = -1;
    },
    press(x, y) {
      audio.wake();
      const stuck = call.mic.stuck ? call.mic.who : -1;
      take(x, y);
      const action = desk.buttonAt(x * width, y * height);
      if (action) {
        act[action](stuck);
        return;
      }
      const mic = desk.micAt(...underPointer(lean.placing, x * width, y * height));
      if (mic >= 0) {
        toggle(mic, stuck);
        return;
      }
      if (hovered < 0) return;
      call.hero = hovered;
      call.reply(hovered);
    },
    drag(x, y, start) {
      if (start) {
        audio.wake();
        take(x, y);
        wrecked = { who: hovered, from: x };
        return;
      }
      take(x, y);
      if (wrecked.who >= 0)
        call.connect(wrecked.who, Math.min(Math.abs(x - wrecked.from) * 3.2, 1));
    },
    end() {
      if (wrecked.who >= 0) call.connect(wrecked.who, 0);
      wrecked.who = -1;
    },
  };

  /** Moves the tiles to their places. */
  const settle = (dt: number) => {
    layout = layOut(CAST.length, call.hero, width, height, surface.pixelRatio);
    const ease = 1 - Math.exp(-10 * dt);
    rects.forEach((rect, i) => {
      const to = layout.tiles[i]!;
      for (const key of ['x', 'y', 'w', 'h'] as const) rect[key] += (to[key] - rect[key]) * ease;
    });
  };

  let seen = '';
  let met = false;
  return {
    settings,
    pointing,
    ui: { camera: webcam.camera },

    frame(frame: Frame) {
      const dt = Math.min(frame.dt, 0.1);
      ({ width, height } = surface);
      const size = `${width} ${height}`;
      if (seen !== size) {
        // A new size takes its layout at once
        layout = layOut(CAST.length, call.hero, width, height, surface.pixelRatio);
        layout.tiles.forEach((rect, i) => Object.assign(rects[i]!, rect));
        seen = size;
      }

      webcam.update(frame);
      if (pointer) hovered = tileUnder(pointer.x, pointer.y);
      rested += dt;
      alone += pointer && wrecked.who >= 0 ? 0 : dt;
      if (alone >= IDLE && !idle) {
        idle = true;
        script.restart();
      }
      if (idle) script.update(dt);
      if (call.left >= 0) {
        call.left += dt;
        if (call.left > AWAY) call.rejoin();
      }
      call.update(dt, watch);
      settle(dt);
      lean.update(dt, call, layout, [width, height], pointed() ? pointer : undefined);

      page.write({
        ...placed(lean.placing),
        size: d.vec2f(width, height),
        scale: layout.unit,
        relief: RELIEF,
      });
      const screened = lean.screen(layout, [width, height]);
      seats.write(
        call,
        {
          width,
          height,
          rects,
          screen: screened.rect,
          slope: screened.slope,
          unit: layout.unit,
          bare: values.source,
          live: webcam.live,
          hovered: pointed() ? hovered : -1,
        },
        values.size,
        dt,
      );
      desk.lay(call, layout, rects, width, height);
      words.update(dt, rects);

      if (webcam.live && !met && (!idle || call.time > OPENED)) {
        met = true;
        // Whoever turns a camera on gets the floor
        call.gather();
        call.hero = YOU;
        call.mute(YOU, false);
        call.people[YOU]!.replied = 0;
        call.reply(YOU);
        idle = false;
        alone = 0;
        greeting = 0;
      }
      if (greeting >= 0) greeting += dt;
      if (greeting > GREETED) {
        greeting = -1;
        alone = 0;
        call.mute(YOU, true);
        call.say(YOU, '');
        call.fumble(YOU);
      }
      met &&= webcam.live;
      stage.pass.record(frame);
      if (call.sharable) share.record(frame, { clear: false });
      const compute = frame.encoder.beginComputePass();
      matcher.record(compute, seats.instances);
      compute.end();
      canvas.record(frame);
      final.record(frame);
    },
  };
}
