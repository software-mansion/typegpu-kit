import { passes, text, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAudio } from './audio.ts';
import { createDisk, PIN } from './disk.ts';
import { createHeadline, layoutOf } from './headline.ts';
import { apply, carry, depth, inverse, type Point } from './plane.ts';
import { printPages } from './sheet.ts';
import { closeAt, createStory } from './story.ts';
import { createTravel } from './travel.ts';

export interface SceneOptions {
  /** The font of the pages and the headline. */
  readonly font: text.Baked;
}

/** How far out a finger can hold the plane. */
const GRIP = 0.96;
/** The slowest fling, in the disk's radii per 60th of a second. */
const SLOW = 2e-4;

/** Every tab you ever opened, in a {4,8} tiling of the Poincaré disk. One of them plays music. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = { speed: 1, ripples: 1, gap: 0.03, sound: true };
  const sans = text.font(root, options.font);
  const pages = await printPages(root, sans);
  const disk = createDisk(root, pages, surface.format);
  const headline = createHeadline(root, sans, surface.format);
  const canvas = passes.create(root, { color: surface });
  canvas.add(disk.drawing, headline.drawing);
  await root.compile();

  const audio = createAudio({ on: () => values.sound });
  const travel = createTravel();
  const story = createStory(travel, {
    speed: () => values.speed,
    gap: () => values.gap,
    onPop: audio.pop,
  });

  let finger: Point | undefined;
  /** Where the last stroke let go, and how far it moves in a 60th of a second. */
  let fling: { at: Point; move: Point } | undefined;
  /** The stroke since the last frame, and its smoothed length per 60th of a second. */
  let stroke: Point = [0, 0];
  let moved: Point = [0, 0];

  /** A point of the surface in the disk, kept off the rim. */
  const inDisk = (x: number, y: number, most = GRIP): Point => {
    const { middle, radius } = layoutOf(surface);
    const at = [
      (x * surface.width - middle[0]) / radius,
      (middle[1] - y * surface.height) / radius,
    ] as const;
    const far = Math.hypot(...at);
    return far > most ? [(at[0] * most) / far, (at[1] * most) / far] : at;
  };

  const pointing: Pointing = {
    press(x, y) {
      audio.wake();
      story.touch();
      // A host sends a click as a stroke of one point, then the press, then the stroke's end
      finger = undefined;
      fling = undefined;
      const { middle, radius } = layoutOf(surface);
      const far = Math.hypot(x * surface.width - middle[0], y * surface.height - middle[1]);
      const [mx, my] = travel.where('music');
      // The pin, a little larger than drawn, for a finger
      const onPin =
        Math.hypot(mx, my) > PIN.from &&
        Math.hypot(
          x * surface.width - middle[0] - mx * PIN.inset * radius,
          y * surface.height - middle[1] + my * PIN.inset * radius,
        ) <
          (PIN.radius + 6) * surface.pixelRatio;
      if (onPin) story.tapMusic();
      else if (far < radius) story.tap(inDisk(x, y, 0.995));
    },
    drag(x, y, start) {
      audio.wake();
      story.touch();
      fling = undefined;
      const to = inDisk(x, y);
      if (!start && finger) {
        travel.pull(finger, to);
        const step = apply(inverse(carry([0, 0], finger)), to);
        stroke = [stroke[0] + step[0], stroke[1] + step[1]];
      } else {
        moved = [0, 0];
        stroke = [0, 0];
      }
      finger = to;
    },
    end() {
      audio.wake();
      if (finger && Math.hypot(...moved) > SLOW) fling = { at: finger, move: moved };
      finger = undefined;
    },
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      speed: { min: 0.3, max: 3, step: 0.1, label: 'travel speed' },
      ripples: { min: 0, max: 2, step: 0.05, label: 'sound ripples' },
      gap: { min: 0.01, max: 0.12, step: 0.005, label: 'gap between tabs' },
      sound: { label: 'sound (after a touch)' },
    },
    readouts: { 'tabs closed': () => story.closed },
  };

  const holeOf = (name: string, pull: number, grow: number) => {
    const place = travel.marked(name);
    if (!place) return { at: d.vec2f(), id: d.vec2i(), state: d.vec4f(0, 1, 0, 0) };
    const [x, y] = travel.where(name);
    return {
      at: d.vec2f(x, y),
      id: d.vec2i(place.address[6]!, place.address[7]!),
      state: d.vec4f(pull, grow, 0, 0),
    };
  };

  const write = (time: number) => {
    const { middle, radius } = layoutOf(surface);
    const { pull, grow, second } = story.holes();
    const [mx, my] = travel.where('music');
    const id = travel.marked('music')!.address;
    const to = travel.middle;
    const pointer = story.cursor();
    const button = closeAt(values.gap);
    const away = (1 - pointer.travel) * radius;
    disk.view.write({
      size: d.vec2f(surface.width, surface.height),
      middle: d.vec2f(middle[0], middle[1]),
      radius,
      pixelRatio: surface.pixelRatio,
      back: d.vec4f(...inverse(travel.view)),
      column0: d.vec3i(to[0]!, to[1]!, to[2]!),
      column1: d.vec3i(to[3]!, to[4]!, to[5]!),
      column2: d.vec3i(to[6]!, to[7]!, to[8]!),
      music: d.vec2f(mx, my),
      musicId: d.vec2i(id[6]!, id[7]!),
      loud: story.loud,
      time,
      ripples: values.ripples,
      gap: values.gap,
      holes: [holeOf('hole', pull, grow), holeOf('second', 0, second)],
      cursor: d.vec4f(
        middle[0] + button[0] * radius + away * 0.35,
        middle[1] - button[1] * radius + away * 0.95,
        pointer.press,
        pointer.shown,
      ),
    });
  };

  return {
    settings,
    pointing,
    frame(frame: Frame) {
      const { dt } = frame;
      if (finger && dt > 0) {
        const per = 0.4 / (dt * 60);
        moved = [moved[0] * 0.6 + stroke[0] * per, moved[1] * 0.6 + stroke[1] * per];
        stroke = [0, 0];
      }
      if (fling) {
        const { at, move } = fling;
        const next = apply(carry([0, 0], at), move);
        travel.pull(at, next, dt * 60);
        const keep = Math.exp(-dt * 3.2);
        fling =
          Math.hypot(...move) > SLOW ? { at, move: [move[0] * keep, move[1] * keep] } : undefined;
        story.touch();
      }
      story.update(dt);
      travel.straighten(finger ?? [0, 0], 1 - Math.exp(-dt * (finger ? 2 : 5)));
      if (story.takeDirty()) disk.shown.write(story.cells);
      const music = travel.where('music');
      audio.play(depth(music), music[0], story.loud > 0.5);
      headline.update(
        surface,
        story.open,
        story.flash,
        story.line,
        story.closed === 0
          ? 'Drag to look around'
          : `Closed ${story.closed}, opened ${story.opened}`,
      );
      write(frame.time);
      canvas.record(frame);
    },
    destroy: () => audio.destroy(),
  };
}
