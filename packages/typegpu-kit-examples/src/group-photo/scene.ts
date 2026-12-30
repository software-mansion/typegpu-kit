import { passes, type Baked, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Settings } from '../settings.ts';
import { createChorus } from './audio.ts';
import { createCrowd } from './crowd.ts';
import { viewOf, type Point } from './disk.ts';
import type { Mood } from './moods.ts';
import { createPhoto, WAVES } from './photo.ts';
import { createTitle } from './title.ts';

export interface SceneOptions {
  /** The font of the group's name. */
  readonly font: Baked;
}

type Start = 'surprise me' | Exclude<Mood, 'calm'>;
const STARTS: readonly Start[] = ['surprise me', 'yawn', 'laugh', 'love', 'gasp', 'sulk'];

/** A point of the disk on the hyperboloid, held short of infinity. */
const lift = ([x, y]: Point) => {
  const far = Math.min(x * x + y * y, 1 - 1e-7);
  return d.vec3f((2 * x) / (1 - far), (2 * y) / (1 - far), (1 + far) / (1 - far));
};

/** A group chat's round photo with everyone in it: a tiling of the hyperbolic plane by faces. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const values = {
    /** What a tap starts. */
    mood: 'surprise me' as Start,
    /** Hyperbolic distance a new mood travels in a second. */
    contagion: 1.7,
    drift: 1,
    sound: true,
  };
  const { photo, drawing } = createPhoto(root);
  const title = createTitle(root, options.font);
  const crowd = createCrowd(values);
  const chorus = createChorus();
  const page = passes.create(root, { color: surface });
  page.add(drawing, title.drawing);
  await root.compile();

  const at = {
    x: 0,
    y: 0,
    radius: 1,
    width: 0,
    pixelRatio: 0,
    height: 0,
    sign: [0, 0] as readonly [number, number],
    em: 0,
  };
  /** Fits the photo and the lines under it to the surface. */
  const layout = () => {
    const { width, height, pixelRatio } = surface;
    if (at.width === width && at.height === height && at.pixelRatio === pixelRatio) return;
    at.pixelRatio = pixelRatio;
    at.width = width;
    at.height = height;
    at.radius = Math.min(height * 0.382, width * 0.455);
    const em = at.radius * 0.128;
    const block = at.radius * 2 + em * 4;
    at.x = width / 2;
    at.y = (height - block) / 2 + at.radius;
    at.em = em / pixelRatio;
    at.sign = title.layout(at.x, at.y + at.radius + em * 0.75, at.em, pixelRatio);
  };
  /** From the surface, 0 to 1 from the top left, to the disk. */
  const onDisk = (x: number, y: number): Point => [
    (x * surface.width - at.x) / at.radius,
    (at.y - y * surface.height) / at.radius,
  ];

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      mood: { label: 'a tap starts', options: STARTS },
      contagion: { min: 0.4, max: 5, step: 0.1 },
      drift: { min: 0, max: 4, step: 0.1 },
      sound: {},
    },
  };

  return {
    settings,
    pointing: {
      move(x: number, y: number) {
        crowd.look(onDisk(x, y));
      },
      leave() {
        crowd.look(undefined);
      },
      press(x: number, y: number) {
        const point = onDisk(x, y);
        const mood = values.mood === 'surprise me' ? undefined : values.mood;
        const started = crowd.tap(point, mood);
        if (started && values.sound) chorus.sing(started, values.contagion);
      },
      drag(x: number, y: number, start: boolean) {
        const point = onDisk(x, y);
        crowd.look(point);
        if (start) crowd.grab(point);
        else crowd.drag(point);
      },
      end() {
        crowd.release();
      },
    },
    frame(frame: Frame) {
      layout();
      crowd.update(Math.min(frame.dt, 0.1));
      title.tell(crowd.mood);
      const waves = crowd.waves().map((wave) => ({
        source: lift(wave.at),
        age: wave.age,
        speed: wave.speed,
        mood: wave.mood,
      }));
      while (waves.length < WAVES)
        waves.unshift({ source: d.vec3f(0, 0, 1), age: 0, speed: 1, mood: 0 });
      photo.write({
        view: viewOf(crowd.place),
        middle: d.vec2f(at.x, at.y),
        radius: at.radius,
        point: surface.pixelRatio,
        gaze: d.vec2f(crowd.gaze.x, crowd.gaze.y + crowd.hop),
        time: frame.time % 3600,
        endless: d.vec2f(...at.sign),
        sign: at.em * 0.56 * 1.3,
        waves,
      });
      page.record(frame);
    },
    destroy() {
      chorus.destroy();
    },
  };
}
