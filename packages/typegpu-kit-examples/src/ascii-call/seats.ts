// Seats the call for the GPU: where each tile is, how fine its cells are, where in the stage its
// picture goes, and how its member is posed

import { d, type TgpuUniform } from 'typegpu';
import { ASPECT, indexOf } from './alphabet.ts';
import type { Call, Person } from './call.ts';
import { CAST, type createLines, FERN, PAGE, SHARE, YOU, type Member, type Rgb } from './cast.ts';
import type { Pose } from './clay.ts';
import type { Rect } from './layout.ts';
import { EYE, STAGE, TEXELS } from './stage.ts';
import { CELLS, PARTS, TILES, type TileInput, type Tiles } from './tiles.ts';

/** The shared screen's tile, and rows of cells on it. */
export const SCREEN = CAST.length;
const SCREEN_ROWS = 50;
/** What pictures in their own colours lie on. */
export const SCREEN_PAPER: Rgb = [0.03, 0.028, 0.05];
/** A cell's height against the tile's mean side when the tile is as large as `LARGE` of the page. */
const FINENESS = 0.0275;
const LARGE = 0.72;
/** How far a tile that is pointed at stands out, in points. */
const LIFT = 26;
/** Seconds a wipe takes to go over a tile and back. */
const WIPE = 1.7;

/** The page as the seats see it. */
export interface Room {
  readonly width: number;
  readonly height: number;
  readonly rects: readonly Rect[];
  /** The shared screen's rectangle, and its slope toward the viewer. */
  readonly screen: Rect;
  readonly slope: readonly [number, number];
  /** Points to pixels. */
  readonly unit: number;
  readonly hovered: number;
  /** How much of every tile shows the picture under its glyphs, 0 to 1. */
  readonly bare: number;
  /** Whether your tile shows the camera. */
  readonly live: boolean;
}

/** The middle of a member's picture and half its height, so that all it must show fits. */
const framed = (who: number, aspect: number, { close, yaw }: Person) => {
  const { frame, closeup = frame, rest }: Member = CAST[who]!;
  const [x, y, half, across] = frame.map((far, i) => far + (closeup[i]! - far) * close);
  // Whoever shows a profile has the picture ahead of it, whichever way it turns
  const side = rest > 0.5 ? Math.max(Math.min(yaw / rest, 1), -1) : 1;
  return [x! * side, y!, Math.max(half!, across! / aspect)] as const;
};

/** Where a mouth is on its tile, through the head's turn and the eye's perspective. */
const mouthOf = (who: number, aspect: number, call: Call) => {
  const { joint, mouth } = CAST[who]!;
  const person = call.people[who]!;
  const { yaw, pitch, bob } = person;
  const [cx, cy, view] = framed(who, aspect, person);
  const out = mouth[2] * Math.cos(pitch) + mouth[1] * Math.sin(pitch);
  const x = joint[0] + out * Math.sin(yaw);
  const y = joint[1] + bob + mouth[1] * Math.cos(pitch) - mouth[2] * Math.sin(pitch);
  const z = joint[2] + out * Math.cos(yaw);
  const near = EYE / (EYE - z) / view / 2;
  return [aspect / 2 + (x - cx) * near, 0.5 - (y - cy) * near] as const;
};

const posed = (call: Call, who: number, stage: d.v4f, aspect: number) => {
  const person = call.people[who]!;
  const { yaw, pitch, roll } = person;
  const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
  const [cr, sr] = [Math.cos(roll), Math.sin(roll)];
  const right = [cy, 0, -sy] as const;
  const up = [sp * sy, cp, sp * cy] as const;
  const [gx, gy] = person.gaze;
  const long = Math.hypot(gx, gy, 1);
  // A frozen camera has no time
  const time = who === FERN ? 0 : call.time % 1000;
  return {
    right: d.vec4f(right[0] * cr + up[0] * sr, up[1] * sr, right[2] * cr + up[2] * sr, time),
    up: d.vec4f(up[0] * cr - right[0] * sr, up[1] * cr, up[2] * cr - right[2] * sr, person.open),
    front: d.vec4f(cp * sy, -sp, cp * cy, person.blink),
    gaze: d.vec4f(gx / long, -gy / long, 1 / long, 0),
    lean: d.vec4f(0, person.bob, 0, 0),
    act: d.vec4f(person.act, person.extra, 0, person.temper),
    frame: d.vec4f(...framed(who, aspect, person), CAST[who]!.dark ? 1 : 0),
    stage,
  };
};

/** How much of a member's tile is wiped clear of glyphs now. */
const uncovered = ({ bare }: Call, who: number) =>
  bare.who === who && bare.since < WIPE ? Math.sin((bare.since / WIPE) * Math.PI) ** 0.6 : 0;

export function createSeats(
  tiles: TgpuUniform<typeof Tiles>,
  poses: TgpuUniform<d.WgslArray<typeof Pose>>,
  lines: ReturnType<typeof createLines>,
) {
  /** How far each member's tile is lifted. */
  const lifts = CAST.map(() => 0);
  /** How much of each member's tile is wiped clear. */
  const bares = CAST.map(() => 0);
  let instances = 0;

  /** Lays every tile out with cells `scale` as large as they should be, or not if they don't fit. */
  const pack = (call: Call, room: Room, size: number, scale: number) => {
    const { rects, screen, width, height } = room;
    const page = Math.sqrt(width * height);
    const shown = call.sharable;
    const all = [...rects, screen];
    const order = all.map((_, i) => i).filter((i) => i !== SCREEN || shown);
    order.sort((a, b) => all[a]!.w * all[a]!.h - all[b]!.w * all[b]!.h || a - b);
    const stages: d.v4f[] = Array.from({ length: SCREEN + 1 }, () => d.vec4f());
    const written: TileInput[] = [];
    let [penX, penY, shelf, first] = [0, 0, 0, 0];

    for (const who of order) {
      const rect = all[who]!;
      const mean = Math.sqrt(rect.w * rect.h);
      const fine =
        who === SCREEN
          ? rect.h / SCREEN_ROWS
          : mean *
            FINENESS *
            (mean / page / LARGE) ** -0.2 *
            size *
            call.coarseness(who) *
            (room.live && who === YOU ? 0.72 : 1);
      const rows = Math.max(Math.round(rect.h / (fine * scale)), 2);
      const cell = d.vec2f((rect.h / rows) * ASPECT, rect.h / rows);
      const columns = Math.ceil(rect.w / cell.x) + 1;
      const [w, h] = [(columns - 1) * TEXELS[0], rows * TEXELS[1]];
      if (w > STAGE[0]) return undefined;
      if (penX + w > STAGE[0]) [penX, penY, shelf] = [0, penY + shelf, 0];
      // Half a column hangs over the tile's edge, and the picture ends at the edge
      stages[who] = d.vec4f(penX, penY, (rect.w / cell.x) * TEXELS[0], h);
      const tile = {
        rect: d.vec4f(rect.x, rect.y, rect.w, rect.h),
        cell,
        columns,
        rows,
        first,
        stage: d.vec2f(penX, penY),
        blast: d.vec2f(...call.blast),
      };
      if (who === SCREEN) {
        const line = lines.place(SHARE);
        const place = d.vec2u(line.start, line.length);
        written.push({
          ...tile,
          slide: call.time * 0.8,
          lift: (rect.w * room.slope[0] + rect.h * room.slope[1]) / 2,
          muted: 0,
          mouth: d.vec2f(),
          line: place,
          before: place,
          own: d.vec2u(...line.own),
          owned: d.vec2u(...line.own),
          flake: 0,
          reach: 99,
          formed: 99,
          blown: -1,
          loud: 0,
          bare: 0,
          // A shared screen is as compressed as they all are
          blocks: 0.7,
          slope: d.vec2f(...room.slope),
          paper: d.vec4f(...SCREEN_PAPER, 1),
          ring: d.vec4f(...PAGE.live, 1),
        });
      } else {
        const person = call.people[who]!;
        const line = lines.place(person.line);
        const before = lines.place(person.before);
        const aspect = rect.w / rect.h;
        const mouth = mouthOf(who, aspect, call);
        written.push({
          ...tile,
          slide: person.slide,
          lift: lifts[who]! * room.unit,
          muted: (person.muted ? 1 : 0) + (person.wasMuted ? 2 : 0),
          mouth: d.vec2f(mouth[0] * rect.h, mouth[1] * rect.h),
          line: d.vec2u(line.start, line.length),
          before: d.vec2u(before.start, before.length),
          own: d.vec2u(...line.own),
          owned: d.vec2u(...before.own),
          flake: indexOf(CAST[who]!.flake),
          reach: person.reach,
          formed: person.formed,
          blown: person.blown,
          loud: person.loud,
          bare: bares[who]!,
          blocks: person.lag > 0.125 ? person.lag : 0,
          slope: d.vec2f(),
          paper: d.vec4f(...(room.live && who === YOU ? SCREEN_PAPER : CAST[who]!.paper), 1),
          ring: d.vec4f(...(person.muted ? PAGE.alarm : PAGE.live), who === call.speaker ? 1 : 0),
        });
      }
      first += columns * rows * PARTS + 1;
      penX += w;
      shelf = Math.max(shelf, h);
    }
    if (first > CELLS || penY + shelf > STAGE[1]) return undefined;
    while (written.length < TILES) written.push({ ...written[0]!, first: 0xffffffff });
    return { written, stages, count: first };
  };

  return {
    /** Instances to match and draw: every tile, and every cell and quarter of one. */
    get instances() {
      return instances;
    },
    /** How much of a member's tile is wiped clear of glyphs, 0 to 1. */
    bareness: (who: number) => bares[who]!,
    /** Where words leave a member whose tile is `rect`, on the page in pixels. */
    mouth(call: Call, who: number, rect: Rect): [number, number] {
      const [x, y] = mouthOf(who, rect.w / rect.h, call);
      return [rect.x + x * rect.h, rect.y + y * rect.h];
    },

    /** Writes everyone's tile and pose, with cells `size` as large as usual. */
    write(call: Call, room: Room, size: number, dt: number) {
      lifts.forEach((lift, who) => {
        const to = who === room.hovered ? LIFT : 0;
        lifts[who] = lift + (to - lift) * (1 - Math.exp(-12 * dt));
      });
      bares.forEach((_, who) => (bares[who] = Math.max(room.bare, uncovered(call, who))));
      let scale = 1;
      let packed = pack(call, room, size, scale);
      while (!packed) packed = pack(call, room, size, (scale *= 1.12));
      instances = packed.count;
      tiles.write(packed.written);
      const { stages } = packed;
      const people = CAST.map((_, who) => {
        const rect = room.rects[who]!;
        return {
          ...posed(call, who, stages[who]!, rect.w / rect.h),
          tile: d.vec4f(rect.x, rect.y, rect.w, rect.h),
          lift: lifts[who]! * room.unit,
          bare: bares[who]!,
        };
      });
      poses.write([...people, { ...people[0]!, stage: stages[SCREEN]! }]);
    },
  };
}
