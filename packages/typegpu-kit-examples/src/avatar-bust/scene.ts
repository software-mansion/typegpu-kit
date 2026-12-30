import { passes, text, type Baked, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAtlas, type Cells } from './atlas.ts';
import { createAudio } from './audio.ts';
import { Busts, RING } from './bust.ts';
import { CAST, MODELS } from './cast.ts';
import { createLabels } from './labels.ts';
import { layOut } from './layout.ts';
import { createLife } from './life.ts';
import {
  BUSY,
  createDust,
  createMarks,
  CURSOR,
  FLIGHT,
  Mark,
  MOUTH,
  ONLINE,
  Ring,
  Sneeze,
} from './marks.ts';
import { INKS, type Inks } from './palette.ts';
import { createPrints, EYE, Look } from './print.ts';

const DEGREES = Math.PI / 180;
/** Sneezes in the air at once. */
const SNEEZES = 3;
/** How far a bust comes out of its ring at a full lean, in head units. */
const OUT = 3.3;
/** How far a quad draws round a resting ring, and round one leaning out, in head units. */
const QUAD = { rest: 1.78, out: 5.4 };
/** Points across a badge, from its middle, and the cursor's height, against the ring's radius. */
const BADGE = 0.115;
const POINTER = 0.36;
/** The lamp's height over the busts, in radians. */
const RISE = 0.58;
/** Lids when shut, in radians, where they meet the lower ones. */
const SHUT = -0.34;

export interface SceneOptions {
  /** The names' font. */
  readonly font: Baked;
  /** Texels of each head's half: across, up and through. Default 64 × 148 × 120. */
  readonly cells?: Cells;
  /** Draws whom they glance at and when. Default `Math.random`. */
  readonly random?: () => number;
}

/** A chat's members as marble busts in round niches, printed in dots that stay on the stone. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const { cells = [64, 148, 120], random } = options;
  const count = CAST.length;
  const values = { dots: 1.35, contrast: 0.6, lamp: -40, inks: 'limestone' as Inks, sound: true };

  const atlas = createAtlas(root, MODELS, cells);
  const busts = root.createUniform(Busts);
  const look = root.createUniform(Look);
  const marks = root.createUniform(d.arrayOf(Mark, count + 1));
  const rings = root.createUniform(d.arrayOf(Ring, count));
  const sneezes = root.createUniform(d.arrayOf(Sneeze, SNEEZES));
  const font = text.font(root, options.font);

  const audio = root.add(createAudio());
  const air: { member: number; at: number }[] = [];
  const life = createLife(
    CAST,
    {
      tap: (_, reaction) => audio.tap(reaction),
      land: () => audio.land(),
      sneeze: (member) => {
        air.unshift({ member, at: time });
        air.length = Math.min(air.length, SNEEZES);
        audio.sneeze();
      },
    },
    random,
  );

  let time = 0;
  const flying = () => air.length;
  let layout = layOut(count, surface.width, surface.height, surface.pixelRatio);

  const canvas = passes.create(root, { color: surface });
  const inks = () => INKS[values.inks];
  const labels = createLabels(root, font, CAST.map(({ name }) => name), inks);
  canvas.add(
    passes.drawing({
      ...passes.fullScreen,
      label: 'wall',
      pixelOf: () => {
        'use gpu';
        return d.vec4f(look.$.wall.rgb, 1);
      },
    }),
    labels.drawing,
    createPrints({ atlas, busts, look, count }),
    createMarks({ marks, count: count + 1, look }),
    createDust({ sneezes, rings, count, look, flying }),
  );
  await root.compile();

  let [width, height] = [0, 0];
  let stale = true;
  const fit = () => {
    if (width === surface.width && height === surface.height && !stale) return;
    ({ width, height } = surface);
    stale = false;
    const { pixelRatio } = surface;
    layout = layOut(count, width, height, pixelRatio);
    const { ink, marble, wall, accent, present } = inks();
    const [turn, rise] = [values.lamp * DEGREES, RISE];
    look.write({
      size: d.vec2f(width, height),
      scale: pixelRatio,
      dot: values.dots * Math.max(pixelRatio, Math.min(layout.unit / 105, 2)),
      light: d.vec3f(Math.sin(turn) * Math.cos(rise), Math.sin(rise), Math.cos(turn) * Math.cos(rise)),
      contrast: values.contrast,
      ink: d.vec4f(...ink, 1),
      marble: d.vec4f(...marble, 1),
      wall: d.vec4f(...wall, 1),
      accent: d.vec4f(...accent, 1),
      present: d.vec4f(...present, 1),
    });
    rings.write(
      layout.spots.map(({ x, y }) => ({ at: d.vec2f(x, y), radius: RING * layout.unit })),
    );
    labels.place(layout, pixelRatio);
  };

  /** Poses every bust, the farthest out last so it covers the rest. */
  const order = CAST.map((_, i) => i);
  const pose = () => {
    const { members } = life;
    const { spots, unit } = layout;
    order.sort((a, b) => members[a]!.lean - members[b]!.lean || a - b);
    busts.write(
      order.map((i) => {
        const m = members[i]!;
        const { mood, temper, gaze } = m;
        const spot = spots[i]!;
        const [cy, sy, cp, sp] = [Math.cos(m.yaw), Math.sin(m.yaw), Math.cos(m.pitch), Math.sin(m.pitch)];
        const [cr, sr] = [Math.cos(m.roll), Math.sin(m.roll)];
        const right = [cy, 0, -sy] as const;
        const up = [sp * sy, cp, sp * cy] as const;
        // Out of the ring, and toward the middle of the wall so that all of it stays in the picture
        const lean = Math.max(m.lean, 0);
        const z = lean * OUT;
        const swell = EYE / (EYE - z - 0.4);
        const room = 1.15 * swell * unit;
        const inside = (at: number, size: number) =>
          Math.min(Math.max(at, Math.min(room, size / 2)), Math.max(size - room, size / 2)) - at;
        const x = (inside(spot.x, width) / unit / swell) * Math.min(lean * 1.4, 1);
        const y = (-inside(spot.y, height) / unit / swell - 0.1) * Math.min(lean * 1.4, 1);
        const follow = gaze[1] * 0.45;
        // One eye takes the higher of its two lids
        const single = CAST[i]!.eye.at.x === 0;
        const [lidL, lidR] = single
          ? [Math.max(mood.lidL, mood.lidR), Math.max(mood.lidL, mood.lidR)]
          : [mood.lidL, mood.lidR];
        const lid = (raised: number) => {
          const open = Math.min(temper.lids + raised + follow, 0.75);
          return Math.max(open + (SHUT - open) * m.blink, SHUT);
        };
        return {
          place: d.vec4f(spot.x, spot.y, unit, QUAD.rest + (QUAD.out - QUAD.rest) * Math.min(lean * 1.15, 1)),
          shift: d.vec3f(x, y, z),
          who: i,
          right: d.vec4f(right[0] * cr + up[0] * sr, up[1] * sr, right[2] * cr + up[2] * sr, 0),
          up: d.vec4f(up[0] * cr - right[0] * sr, up[1] * cr, up[2] * cr - right[2] * sr, 0),
          front: d.vec4f(cp * sy, -sp, cp * cy, 0),
          gaze: d.vec4f(...gaze, temper.pupilSize * mood.pupil),
          lids: d.vec4f(
            lid(lidL),
            lid(lidR),
            temper.lower - mood.squint - follow * 0.4 - 0.08 * m.blink,
            mood.slant,
          ),
          brows: d.vec4f(mood.browL, mood.browR, mood.sour, mood.puff),
          extra: d.vec4f(mood.open, m.shades === undefined ? 0 : 1, m.shades ?? 0, m.ring),
        };
      }),
    );

    const { cursor } = life;
    const radius = (RING * unit) / surface.pixelRatio;
    marks.write([
      ...CAST.map(({ aloof }, i) => ({
        at: d.vec2f(spots[i]!.x + RING * unit * 0.72, spots[i]!.y + RING * unit * 0.72),
        size: Math.max(radius * BADGE, 4),
        kind: members[i]!.lean > 0.4 ? 0 : aloof ? BUSY : ONLINE,
      })),
      { at: d.vec2f(cursor.x, cursor.y), size: radius * POINTER, kind: cursor.shown ? CURSOR : 0 },
    ]);

    while (air.length > 0 && time - air.at(-1)!.at > FLIGHT) air.pop();
    if (air.length > 0) {
      sneezes.write(
        Array.from({ length: SNEEZES }, (_, i) => {
          const sneeze = air[i];
          const spot = spots[sneeze?.member ?? 0]!;
          return {
            at: d.vec2f(spot.x + MOUTH.x * unit, spot.y - MOUTH.y * unit),
            unit,
            since: sneeze ? time - sneeze.at : 9,
          };
        }),
      );
    }
  };

  /** What the wall says of itself, and each member of itself. */
  const say = () => {
    const { members, hovered, watching, cursor } = life;
    const busy = cursor.shown > 0 || life.attended;
    const line = busy
      ? hovered >= 0
        ? `${count} members, ${watching - 1} watching ${CAST[hovered]!.name}`
        : `${count} members, ${watching} watching you`
      : `${count} members, pretending not to look`;
    labels.say(
      layout,
      line,
      members.map((m, i) => {
        if (m.says) return m.says;
        if (hovered === i) return 'yes?';
        if (m.focus === 'pointer') return 'watching you';
        return CAST[i]!.presence;
      }),
    );
  };

  const settings: Settings<typeof values> = {
    values,
    knobs: {
      dots: { label: 'dot size', min: 0.8, max: 4, step: 0.05, folder: 'print' },
      contrast: { min: 0, max: 1, step: 0.01, folder: 'print' },
      lamp: { label: 'lamp (degrees)', min: -100, max: 100, step: 1, folder: 'print' },
      inks: { options: Object.keys(INKS) as Inks[], folder: 'print' },
      sound: {},
    },
    write() {
      stale = true;
      audio.on = values.sound;
    },
    actions: {
      sneeze: () => life.react(Math.floor(Math.random() * count), 'sneeze'),
      'shades on': () => CAST.forEach((_, i) => life.react(i, 'shades')),
    },
  };

  const point = (x: number, y: number) => life.point(x * width, y * height);
  const pointing: Pointing = {
    move: point,
    leave: () => life.leave(),
    press(x, y) {
      audio.wake();
      point(x, y);
      const { spots, unit } = layout;
      const member = spots.findIndex(
        (spot) => Math.hypot(spot.x - x * width, spot.y - y * height) < unit * RING * 1.05,
      );
      if (member >= 0) life.react(member);
    },
    drag(x, y, start) {
      if (start) audio.wake();
      life.hold(true);
      point(x, y);
    },
    end: () => life.hold(false),
  };

  let baked = false;
  return {
    settings,
    pointing,

    frame(frame: Frame) {
      if (!baked) {
        atlas.record(frame);
        baked = true;
      }
      fit();
      time += frame.dt;
      life.update(Math.min(frame.dt, 0.1), layout, width, height);
      pose();
      say();
      canvas.record(frame);
    },
  };
}
