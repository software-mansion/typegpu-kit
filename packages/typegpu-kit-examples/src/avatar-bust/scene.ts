import { passes, text, type Baked, type Frame, type Scope, type Surface } from '@typegpu/kit';
import { d } from 'typegpu';
import type { Pointing } from '../contract.ts';
import type { Settings } from '../settings.ts';
import { createAtlas, type Cells } from './atlas.ts';
import { createAudio } from './audio.ts';
import { createBubbles } from './bubbles.ts';
import { Busts, EYE, JOINT, REST, RING } from './bust.ts';
import { CAST, MODELS } from './cast.ts';
import { createLabels } from './labels.ts';
import { layOut, leaned } from './layout.ts';
import { createLife } from './life.ts';
import {
  BUSY,
  createDust,
  createMarks,
  CURSOR,
  FLIGHT,
  Mark,
  ONLINE,
  RIPPLE,
  Ring,
  Sneeze,
} from './marks.ts';
import { INKS, type Inks } from './palette.ts';
import { createPrints, Look } from './print.ts';

const DEGREES = Math.PI / 180;
/** Sneezes in the air at once. */
const SNEEZES = 3;
/** How far a quad draws round a resting ring, and round one leaning out, in head units. */
const QUAD = { rest: 1.92, out: 5.4 };
/** Points across a badge, from its middle, and the cursor's height, against the ring's radius. */
const BADGE = 0.115;
const POINTER = 0.52;
/** Seconds a click's ring shows, and how wide it gets, against the ring's radius. */
const CLICKED = 0.5;
const WIDE = 0.55;
/** The lamp's height over the busts, in radians. */
const RISE = 0.58;
/** Lids when shut, in radians, where they meet the lower ones. */
const SHUT = -0.34;

export interface SceneOptions {
  /** The names' font. */
  readonly font: Baked;
  /** Texels of each head's half: across, up and through. Default 56 × 132 × 108. */
  readonly cells?: Cells;
  /** Draws whom they glance at and when. Default `Math.random`. */
  readonly random?: () => number;
}

/** A chat's members as marble busts in round niches, printed in dots that stay on the stone. */
export async function createScene(root: Scope, surface: Surface, options: SceneOptions) {
  const { cells = [56, 132, 108], random = Math.random } = options;
  const count = CAST.length;
  const values = { dots: 1.6, contrast: 0.7, lamp: -40, inks: 'limestone' as Inks, sound: true };

  const atlas = createAtlas(root, MODELS, cells);
  const busts = root.createUniform(Busts);
  const look = root.createUniform(Look);
  const marks = root.createUniform(d.arrayOf(Mark, count + 2));
  const rings = root.createUniform(d.arrayOf(Ring, count));
  const sneezes = root.createUniform(d.arrayOf(Sneeze, SNEEZES));
  const font = text.font(root, options.font);

  const audio = root.add(createAudio());
  /** The last sneezes, each in a place of its own until its dust has settled. */
  const air = Array.from({ length: SNEEZES }, () => ({ x: 0, y: 0, at: -FLIGHT }));
  let sneezed = 0;
  const flying = () => air.some(({ at }) => time - at < FLIGHT);
  const click = { x: 0, y: 0, at: -CLICKED };
  const clicked = (x: number, y: number) => Object.assign(click, { x, y, at: time });
  const life = createLife(
    CAST,
    {
      tap: (_, reaction) => audio.tap(reaction),
      land: () => audio.land(),
      sneeze: (member, asked) => {
        air[sneezed++ % SNEEZES] = { ...mouthOf(member), at: time };
        if (asked) audio.sneeze();
      },
      click: clicked,
    },
    random,
  );

  let time = 0;
  let layout = layOut(count, surface.width, surface.height, surface.pixelRatio);

  const canvas = passes.create(root, { color: surface });
  const inks = () => INKS[values.inks];
  const labels = createLabels(
    root,
    font,
    CAST.map(({ name }) => name),
    inks,
  );
  const bubbles = createBubbles(root, font, look, count);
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
    createMarks({ marks, count: count + 2, look }),
    createDust({ sneezes, rings, count, look, flying }),
    ...bubbles.drawings,
  );
  await root.compile();

  let [width, height, ratio] = [0, 0, 0];
  let stale = true;
  const fit = () => {
    const same = width === surface.width && height === surface.height;
    if (same && ratio === surface.pixelRatio && !stale) return;
    if (width && !same) life.resize(surface.width / width, surface.height / height);
    ({ width, height } = surface);
    stale = false;
    const { pixelRatio } = surface;
    ratio = pixelRatio;
    layout = layOut(count, width, height, pixelRatio);
    const { ink, marble, wall, accent, present } = inks();
    const [turn, rise] = [values.lamp * DEGREES, RISE];
    look.write({
      size: d.vec2f(width, height),
      scale: pixelRatio,
      dot: values.dots * Math.max(pixelRatio, Math.min(layout.unit / 105, 2)),
      light: d.vec3f(
        Math.sin(turn) * Math.cos(rise),
        Math.sin(rise),
        Math.cos(turn) * Math.cos(rise),
      ),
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
        const [cy, sy, cp, sp] = [
          Math.cos(m.yaw),
          Math.sin(m.yaw),
          Math.cos(m.pitch),
          Math.sin(m.pitch),
        ];
        const [cr, sr] = [Math.cos(m.roll), Math.sin(m.roll)];
        const right = [cy, 0, -sy] as const;
        const up = [sp * sy, cp, sp * cy] as const;
        const reach = QUAD.rest + (QUAD.out - QUAD.rest) * Math.min(Math.max(m.lean, 0) * 1.15, 1);
        const shades = m.shades ?? 0;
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
          place: d.vec4f(spot.x, spot.y, unit, Math.max(reach, shades > 0.3 ? 1.2 + shades : 0)),
          shift: d.vec3f(...leaned(layout, i, m.lean).shift),
          who: i,
          right: d.vec4f(
            right[0] * cr + up[0] * sr,
            up[1] * sr,
            right[2] * cr + up[2] * sr,
            CAST[i]!.creases ?? 0,
          ),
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
          extra: d.vec4f(
            mood.open,
            m.shades === undefined ? 0 : 1,
            shades,
            m.ring * Math.min(Math.max((0.8 - m.lean) / 0.4, 0), 1),
          ),
        };
      }),
    );

    const { pointer, shown } = life;
    const radius = (RING * unit) / surface.pixelRatio;
    const since = Math.min((time - click.at) / CLICKED, 1);
    marks.write([
      ...CAST.map(({ aloof }, i) => {
        // Gone before a bust that leans out would wear it
        const left = Math.min(Math.max((0.25 - members[i]!.lean) / 0.18, 0), 1);
        const [x, y] = [spots[i]!.x + RING * unit * 0.72, spots[i]!.y + RING * unit * 0.72];
        return {
          place: d.vec3f(x, y, Math.max(radius * BADGE, 4) * left),
          kind: left === 0 ? 0 : aloof ? BUSY : ONLINE,
          age: 0,
        };
      }),
      {
        place: d.vec3f(click.x, click.y, radius * WIDE * (1 - (1 - since) ** 3)),
        kind: since < 1 ? RIPPLE : 0,
        age: since,
      },
      {
        place: d.vec3f(pointer.x, pointer.y, radius * POINTER),
        kind: shown ? CURSOR : 0,
        age: pointer.turn,
      },
    ]);

    if (flying()) {
      sneezes.write(air.map(({ x, y, at }) => ({ at: d.vec2f(x, y), unit, since: time - at })));
    }
  };

  /** Where a member's mouth is on the wall, in pixels, however it holds its head. */
  const mouthOf = (index: number) => {
    const { yaw, pitch, lean } = life.members[index]!;
    const [, y, z] = CAST[index]!.mouth;
    const [up, front] = [y - JOINT.y, z + 0.1 - JOINT.z];
    const { shift } = leaned(layout, index, lean);
    const [cp, sp] = [Math.cos(pitch), Math.sin(pitch)];
    const out = up * sp + front * cp;
    const at = [
      Math.sin(yaw) * out + REST.x + shift[0],
      up * cp - front * sp + JOINT.y + REST.y + shift[1],
      Math.cos(yaw) * out + JOINT.z + REST.z + shift[2],
    ] as const;
    const near = (layout.unit * EYE) / (EYE - at[2]);
    const spot = layout.spots[index]!;
    return { x: spot.x + at[0] * near, y: spot.y - at[1] * near };
  };

  /** What the wall says of itself, and each member of itself and out loud. */
  const say = (dt: number) => {
    const { members, hovered, watching, attended } = life;
    const line = attended
      ? hovered >= 0
        ? `${count} members, ${Math.max(watching - 1, 0)} watching ${CAST[hovered]!.name}`
        : `${count} members, ${watching} watching you`
      : members.filter(({ shades }) => shades !== undefined).length > count / 2
        ? `${count} members, too cool to reply`
        : `${count} members, pretending not to look`;
    labels.say(
      layout,
      line,
      members.map(({ doing }, i) => doing ?? CAST[i]!.presence),
    );
    bubbles.say(
      members.map((m, i) => {
        const { middle, swell } = leaned(layout, i, m.lean);
        const reach = layout.unit * swell;
        // As loud as it is near, and a sneeze louder still
        const loud = m.speech === 'CHOO!' ? 1.8 : Math.min(swell, 1.5);
        return { words: m.speech, loud, x: middle.x + reach * 0.68, y: middle.y - reach * 0.5 };
      }),
      layout,
      surface.pixelRatio,
      inks().ink,
      dt,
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
      sneeze: () => life.react(Math.floor(random() * count), 'sneeze'),
      'shades on': () => CAST.forEach((_, i) => life.react(i, 'shades')),
    },
  };

  const point = (x: number, y: number) => life.point(x * surface.width, y * surface.height);
  const pointing: Pointing = {
    move: point,
    leave: () => life.leave(),
    press(x, y) {
      audio.wake();
      point(x, y);
      clicked(x * surface.width, y * surface.height);
      const member = life.memberAt(layout, x * surface.width, y * surface.height);
      if (member >= 0) life.poke(member);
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
      life.update(Math.min(frame.dt, 0.1), layout);
      pose();
      say(frame.dt);
      canvas.record(frame);
    },
  };
}
