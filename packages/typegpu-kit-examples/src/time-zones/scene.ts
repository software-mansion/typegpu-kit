import { srgbToLinear, hexToRgb } from '@typegpu/color';
import {
  clock,
  passes,
  post,
  targets,
  type Baked,
  type Frame,
  type Scope,
  type Surface,
} from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createSound } from './audio.ts';
import { createActing, type Role } from './acting.ts';
import { CAST, clockFace, doing, joins, localHour } from './cast.ts';
import { createLabels } from './labels.ts';
import { createPage, SLOTS } from './page.ts';
import { DONE, INK, PAPER } from './palette.ts';
import { createShow, MISSING, type Aim } from './show.ts';
import { stageOf, type Stage } from './stage.ts';
import { seasonOf, sunOver } from './sun.ts';
import { createTables } from './tables.ts';
import { COUNT, createWindows, Panes } from './window.ts';

const NOTES = [
  '',
  '',
  'Two of you.',
  'Not even half.',
  'Not even half.',
  'A bare majority.',
  'Still no.',
  'So close.',
  'So close.',
];

export interface SceneOptions {
  readonly font: Baked;
}

/** The bearing from where a window faces to the sun, from -180 to 180 degrees. */
const turnTo = (bearing: number, faces: number) => ((((bearing - faces) % 360) + 540) % 360) - 180;

const linear = (hex: string) => srgbToLinear(hexToRgb(hex));

/** Whether a point is in a box, or `room` pixels from it. */
const inside = (box: Stage['bar'], x: number, y: number, room: number) =>
  x > box.x - room &&
  x < box.x + box.width + room &&
  y > box.y - room &&
  y < box.y + box.height + room;

/** A box as its middle and half size. */
const middle = ({ x, y, width: w, height: h }: Stage['bar']) =>
  d.vec4f(x + w / 2, y + h / 2, w / 2, h / 2);

/** A meeting scheduler whose nine colleagues sit in front of their own real skies. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { day: 170, haze: 1, pace: 1, sound: true };
  const haze = root.createUniform(d.f32, values.haze);
  const seconds = root.createUniform(d.f32);
  const tables = createTables(root, haze);
  const acting = createActing(root);
  const panes = root.createBuffer(Panes).$usage('uniform');
  const windows = createWindows(root, {
    tables,
    panes,
    poses: acting.poses,
    seconds,
    looks: CAST.map(({ skin, shirt, hair, trim }) => ({
      skin: linear(skin),
      shirt: linear(shirt),
      hair: linear(hair),
      trim: linear(trim),
    })),
  });
  const { page, calendar, button, letters, pointer } = createPage(root, tables);
  const labels = createLabels(root, options.font);

  const screen = targets.create(root, surface, { flat: { format: 'rgba8unorm', sampled: true } });
  const wall = passes.create(root, { color: screen.flat, clearColor: [...PAPER, 1] });
  wall.add(windows, calendar, button);
  const smooth = post.fxaa(root, { format: surface.format, source: screen.flat });
  const words = passes.create(root, { color: surface });
  words.add(letters, labels.drawing, pointer);
  await root.compile();

  const places = CAST.map(({ place: [north, east] }) => d.vec2f(north, east));
  let season = seasonOf(values.day);
  let sunny = d.vec2f(season.declination, season.ahead);
  let stale = true;

  /** Each city's hour UTC when the sun hangs low in its own window. */
  const golden = () =>
    CAST.map(({ faces }, i) => {
      let best = 12;
      let least = Infinity;
      for (let hour = 0; hour < 24; hour += 1 / 12) {
        const sun = sunOver(places[i]!, hour, sunny);
        const cost = Math.abs(sun.x - 2.6) + Math.max(0, Math.abs(turnTo(sun.y, faces)) - 50);
        if (cost < least) [best, least] = [hour, cost];
      }
      return best;
    });
  const show = createShow(COUNT);
  show.prefer(golden());

  /** The quarters of the day each colleague can join, as bits. */
  const freeOf = (i: number) => {
    const bits = [0, 0, 0];
    for (let slot = 0; slot < SLOTS; slot++) {
      const local = localHour(CAST[i]!, (slot + 0.5) / 4, values.day);
      if (joins(doing(CAST[i]!, local)[1])) bits[slot >> 5]! |= 1 << (slot & 31);
    }
    return d.vec3u(bits[0]! >>> 0, bits[1]! >>> 0, bits[2]! >>> 0);
  };
  let open = CAST.map((_, i) => freeOf(i));

  const roles: Role[] = CAST.map(() => ({ act: 'work', night: 0 }));
  /** Eased shares, from 0 to 1, of who joins, parties and sleeps. */
  const joined = new Float32Array(COUNT);
  const partying = new Float32Array(COUNT);
  const snoring = new Float32Array(COUNT);
  const bounce = clock.spring({ stiffness: 260, damping: 15, value: 1 });
  let counted = -1;
  let sized = [surface.width, surface.height] as const;
  let stage: Stage = stageOf(...sized);

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      day: { label: 'day of the year', min: 1, max: 365, step: 1 },
      haze: { min: 0.2, max: 6, step: 0.1 },
      pace: { label: 'idle pace', min: 0, max: 2, step: 0.05 },
      sound: {},
    },
    write(key) {
      sound.on = values.sound;
      if (key === 'haze' || !key) {
        haze.write(values.haze);
        stale = true;
      }
      if (key === 'day' || !key) {
        season = seasonOf(values.day);
        sunny = d.vec2f(season.declination, season.ahead);
        open = CAST.map((_, i) => freeOf(i));
        show.prefer(golden());
      }
    },
    actions: { 'make it an email': () => show.send() },
  };

  const sound = createSound();
  const joining = new Uint8Array(COUNT);
  let from = 0;
  let onBar = false;
  const pointing: Pointing = {
    press(x, y) {
      sound.start();
      const px = x * surface.width;
      const py = y * surface.height;
      if (inside(stage.button, px, py, 8 * stage.scale)) return show.send();
      if (inside(stage.bar, px, py, 16 * stage.scale)) {
        return show.seek(((px - stage.bar.x) / stage.bar.width) * 24);
      }
      const hit = stage.panes.findIndex((pane) => inside(pane, px, py, 0));
      if (hit >= 0) show.poke(hit);
    },
    drag(x, y, start) {
      const px = x * surface.width;
      if (start) {
        sound.start();
        onBar = inside(stage.bar, px, y * surface.height, 24 * stage.scale);
        from = px;
        show.hold();
      }
      if (onBar) show.seek(((px - stage.bar.x) / stage.bar.width) * 24);
      else show.nudge(((px - from) / stage.bar.width) * 24);
      from = px;
    },
    end: () => show.release(),
  };

  /** What the loop's pointer went to last, and how far it still has to go. */
  let aimed: Aim = 'playhead';
  let short: readonly [x: number, y: number] = [0, 0];
  let grip = 0;
  const targetOf = (aim: Aim): readonly [x: number, y: number] => {
    const { bar, button: box } = stage;
    if (aim === 'button') return [box.x + box.width * 0.72, box.y + box.height * 0.5];
    if (aim === 'playhead')
      return [bar.x + (bar.width * show.hour) / 24, bar.y + bar.height * 0.62];
    const { x, y, width, height, side, unit } = stage.panes[MISSING]!;
    return [x + width / 2 + side * unit, y + height * 0.56];
  };
  /** Moves the loop's own pointer by `dt` seconds. */
  const pointerAfter = (dt: number) => {
    const { aim } = show;
    const [x, y] = targetOf(aim);
    if (aim !== aimed) {
      const [wasX, wasY] = targetOf(aimed);
      short = [short[0] + wasX - x, short[1] + wasY - y];
      aimed = aim;
    }
    const left = Math.exp(-dt * 7);
    short = [short[0] * left, short[1] * left];
    grip += (show.tapping - grip) * clock.ease(dt, 25);
    return d.vec4f(x + short[0], y + short[1], show.ghost, grip);
  };

  /** Where a letter is on its arc from the button to a colleague. */
  const letterAt = (i: number) => {
    const way = show.letterOf(i);
    if (way < 0) return d.vec4f();
    const { button: box, scale } = stage;
    const { x, y, width, height, side, unit } = stage.panes[i]!;
    const start = [box.x + box.width / 2, box.y + box.height / 2] as const;
    const to = [x + width / 2 + side * unit * 0.4, y + height * 0.5] as const;
    const t = Math.min(1, way) ** 1.4;
    const lift = Math.sin(t * Math.PI) * 90 * scale;
    // It swells as it lands, and is gone
    const size = Math.min(1, way * 6) * (way < 1 ? 1 + t * 0.5 : Math.max(0, 1.25 - way) * 6);
    return d.vec4f(
      start[0] + (to[0] - start[0]) * t,
      start[1] + (to[1] - start[1]) * t - lift,
      size * (stage.wide ? 19 : 13) * scale,
      Math.sin(t * Math.PI * 2 + i) * 0.35,
    );
  };

  return {
    settings,
    pointing,

    frame(frame: Frame) {
      const { width, height } = surface;
      const { dt } = frame;
      if (width !== sized[0] || height !== sized[1]) {
        sized = [width, height];
        stage = stageOf(width, height);
      }
      seconds.write(frame.time);
      show.update(dt, values.pace);

      let count = 0;
      const soft = counted < 0 ? 1 : clock.ease(dt, 14);
      const each = CAST.map((who, i) => {
        const hour = show.hourOf(i);
        const local = localHour(who, hour, values.day);
        // Nobody changes plans while the skies are on their way
        const [, planned, saying] = doing(who, localHour(who, show.hour, values.day));
        const mailed = show.mailed(i);
        const act = show.actOf(i, planned, who.relieved[0]);
        const sun = sunOver(places[i]!, hour, sunny);
        const free = mailed || joins(planned);
        if (free) count++;
        if (counted >= 0 && free !== (joining[i] === 1) && !mailed) sound.turn(i, free);
        joining[i] = free ? 1 : 0;
        roles[i] = { act, night: Math.min(1, Math.max(0, (3 - sun.x) / 8)) };
        joined[i]! += ((free ? 1 : 0) - joined[i]!) * soft;
        partying[i]! += ((act === 'party' ? 1 : 0) - partying[i]!) * soft;
        snoring[i]! += ((act === 'asleep' ? 1 : 0) - snoring[i]!) * soft;
        return {
          time: clockFace(local),
          says: mailed
            ? who.relieved[1]
            : show.poked(i)
              ? joins(planned)
                ? 'hey!'
                : 'no.'
              : saying,
          joins: joined[i]!,
          hour,
          sun: d.vec2f(sun.x, turnTo(sun.y, who.faces)),
        };
      });
      acting.update(roles, frame.time, dt);
      panes.write(
        stage.panes.map((pane, i) => ({
          rect: d.vec4f(
            pane.x + pane.width / 2,
            pane.y + pane.height / 2,
            pane.width / 2,
            pane.height / 2,
          ),
          sun: each[i]!.sun,
          unit: pane.unit,
          joins: joined[i]!,
          party: partying[i]!,
          asleep: snoring[i]!,
          side: pane.side,
          plate: stage.plate,
        })),
      );
      page.write({
        bar: middle(stage.bar),
        button: middle(stage.button),
        season: sunny,
        scale: stage.scale,
        pressed: show.pressed,
        done: show.done,
        pointer: pointerAfter(dt),
        letters: CAST.map((_, i) => letterAt(i)),
        rows: each.map(({ hour }, i) => ({
          place: places[i]!,
          hour,
          free: open[i]!,
        })),
      });

      if (count !== counted) {
        if (counted >= 0) bounce.velocity = count === COUNT ? 5 : 1.6;
        if (count === COUNT) sound.chord();
        counted = count;
      }
      bounce.step(1, dt);
      const happy = count === COUNT;
      const hour = show.hour;
      labels.update(stage, {
        title: happy ? 'This could have been an email' : 'Find a time that works for everyone',
        count: String(count),
        note: happy
          ? stage.wide
            ? 'Everyone replies at their own golden hour.'
            : 'Everyone replies later.'
          : `${clockFace(hour)} UTC${stage.wide ? ` works for ${count}` : ''}. ${NOTES[count]}`,
        button: happy ? 'Sent' : 'Make it an email',
        clock: happy ? '' : clockFace(hour),
        each,
        bounce: bounce.value,
        tint: happy ? DONE : INK,
        head: hour / 24,
        pressed: show.pressed,
        sent: happy,
      });

      if (stale) {
        const pass = frame.encoder.beginComputePass({ label: 'air' });
        tables.bake(pass);
        pass.end();
        stale = false;
      }
      wall.record(frame);
      smooth.record(frame.encoder, surface.view(frame));
      words.record(frame, { clear: false });
    },
    destroy: () => sound.destroy(),
  };
}
