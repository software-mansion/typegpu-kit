import { d, std, tgpu, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import { ANIMALS, hex } from './animals.ts';
import { DT, type Cloth } from './cloth.ts';
import { MOST_COLUMNS, POST } from './layout.ts';

/** Rows of posts whose moods are kept, in a ring. */
const ROWS = 8;
const INK = hex('#17131f');

/** Where an animal's eyes and mouth are, in the units of its portrait. */
const Face = d.struct({
  /** The right eye; the left one mirrors it. */
  eye: d.vec2f,
  radius: d.f32,
  /** The pupil's radius for the eye's. */
  pupil: d.f32,
  /** How far the lids hang when nothing happens: 0 open, 1 half shut. */
  droop: d.f32,
  /** How much it lets things get to it: 0 for not at all. */
  nerves: d.f32,
  /** Height of the mouth, and half its width, 0 for a beak. */
  mouth: d.vec2f,
  /** How far its corners turn up, or down below 0. */
  smile: d.f32,
  white: d.vec3f,
  lid: d.vec3f,
  lip: d.vec3f,
});

const WHITE = hex('#fffdf8');
const face = (
  eye: [number, number],
  radius: number,
  pupil: number,
  droop: number,
  mouth: [number, number],
  smile: number,
  lid: string,
  nerves: number,
  white = WHITE,
  lip = INK,
) =>
  Face({
    eye: d.vec2f(...eye),
    radius,
    pupil,
    droop,
    nerves,
    mouth: d.vec2f(...mouth),
    smile,
    white,
    lid: hex(lid),
    lip,
  });

/** In the order of `ANIMALS`. */
const FACES = tgpu.const(d.arrayOf(Face, ANIMALS.length), [
  face([0.3, 0.12], 0.215, 0.62, 0.62, [-0.3, 0.11], -0.35, '#f08a2e', 0.9),
  face([0.31, 0.15], 0.235, 0.7, 0.35, [0, 0], 0, '#8a56c4', 0.45),
  face([0.19, 0.06], 0.145, 0.55, 0.5, [-0.5, 0.13], 0.4, '#453a57', 0.6, WHITE, hex('#f2b8c6')),
  face([0.3, 0.2], 0.115, 0.6, 0.55, [-0.36, 0.06], -0.2, '#8a4630', 1),
  face([0.3, 0.07], 0.145, 0.6, 0.15, [-0.35, 0.12], 0.5, '#4a4b5c', 1),
  face([0.45, 0.06], 0.1, 0.78, 0, [-0.13, 0.27], 0.55, '#ff9db6', 0.7),
  face([0.26, 0.32], 0.115, 0.55, 0.1, [0, 0], 0, '#7282ad', 1),
  face([0.27, 0.07], 0.12, 0.62, 1.05, [-0.27, 0.24], 0.5, '#5b3d2a', 0.15),
  face([0.43, 0.14], 0.225, 0.5, 0, [-0.3, 0.09], -0.4, '#e8601a', 1.1),
  face([0.25, 0.22], 0.155, 0.66, 0.1, [-0.31, 0.15], 0.6, '#9a5527', 1),
  face([0.26, 0.17], 0.135, 0.62, 0.75, [-0.26, 0.11], 0.25, '#e3cba9', 0.8),
  face([0.42, 0.39], 0.2, 0.55, 0.5, [-0.16, 0.42], 0.22, '#48a038', 0.2),
]);

/** What a post's animal makes of what the cloth does to it. */
const Mood = d.struct({
  /** How far each eye bulges, by the stretch under it. */
  bulge: d.vec2f,
  /** 0 bored to 1 aghast. */
  alarm: d.f32,
  /** Rises when it is flung about, and wears off. */
  dizzy: d.f32,
  /** 1 while its eyes are pulled out of shape, wearing off after. */
  strain: d.f32,
  /** Where each eye looks, up to 1 long. */
  left: d.vec2f,
  right: d.vec2f,
});

/** What the finger is doing, for the faces. */
export const Notice = d.struct({
  /** What every eye is on, in world units, and how much: 0 looks ahead. */
  at: d.vec3f,
  drawn: d.f32,
  dt: d.f32,
  seconds: d.f32,
  /** Rows of posts pulled out since the start. */
  rows: d.i32,
  /** 1 while the finger holds the page. */
  held: d.f32,
  /** How easily a flung face gets dizzy. */
  whirl: d.f32,
  /** 0 for faces that take no notice. */
  react: d.f32,
});

/** The animal in a post, counted from the middle column and down from the first row there was. */
export const animalOf = (column: number, line: number, columns: number) => {
  'use gpu';
  const place = line * columns + column - std.intdiv(columns, d.i32(2));
  const count = d.i32(ANIMALS.length);
  return d.u32(((place % count) + count) % count);
};

const moodOf = (column: number, line: number) => {
  'use gpu';
  const rows = d.i32(ROWS);
  return d.u32((((line % rows) + rows) % rows) * d.i32(MOST_COLUMNS) + column);
};

/** Feels the cloth under each face once a frame, and draws its eyes and mouth over the print. */
export function createFaces(root: TgpuRoot, cloth: Cloth) {
  const { plan } = cloth;
  const notice = root.createUniform(Notice);
  const moods = root.createBuffer(d.arrayOf(Mood, ROWS * MOST_COLUMNS)).$usage('storage');
  const felt = moods.as('mutable');
  const read = moods.as('readonly');

  /** Position and stretch of the cloth at a place on the print. */
  const Patch = d.struct({ at: d.vec3f, stretch: d.f32, speed: d.f32 });
  const patchAt = (print: d.v2f) => {
    'use gpu';
    const step = plan.$.spacing;
    const last = d.vec2f(plan.$.size) - 4;
    const cell = d.vec2u(
      std.clamp(
        d.vec2f((print.x + plan.$.reach) / step, (print.y + plan.$.rolled) / step),
        d.vec2f(3),
        last,
      ),
    );
    const at = cloth.at(cell.x, cell.y);
    const across = cloth.at(cell.x + 3, cell.y) - cloth.at(cell.x - 3, cell.y);
    const down = cloth.at(cell.x, cell.y + 3) - cloth.at(cell.x, cell.y - 3);
    return Patch({
      at,
      stretch: std.max(std.length(across), std.length(down)) / (6 * step),
      speed: std.length(at - cloth.wasAt(cell.x, cell.y)) / DT,
    });
  };

  const feel = root.createComputePipeline({
    compute: tgpu.computeFn({
      workgroupSize: [MOST_COLUMNS, ROWS - 2],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      if (gid.x >= plan.$.columns) {
        return;
      }
      const onPage = d.i32(gid.y) - 1;
      const line = onPage - notice.$.rows;
      const which = animalOf(d.i32(gid.x), line, d.i32(plan.$.columns));
      const looks = FACES.$[which];
      const half = plan.$.post / 2;
      const middle = d.vec2f(
        d.f32(gid.x) * (plan.$.post + plan.$.gap) + plan.$.gap + half - plan.$.half,
        d.f32(onPage) * plan.$.pitch + plan.$.gap + half * POST.portrait,
      );
      const aside = d.vec2f(looks.eye.x, -looks.eye.y) * half;
      const left = patchAt(middle + d.vec2f(-aside.x, aside.y));
      const right = patchAt(middle + aside);

      const index = moodOf(d.i32(gid.x), line);
      const old = Mood(felt.$[index]);
      const dt = notice.$.dt;
      const tug = std.max(left.stretch, right.stretch);
      const speed = std.max(left.speed, right.speed);
      const off = notice.$.at - (left.at + right.at) / 2;
      const near = std.exp(-std.dot(off, off) * 2.2);

      const wide =
        std.saturate(
          std.max((tug - 1.12) * 3.2, (speed - 1.2) * 0.35) + near * notice.$.drawn * 0.5,
        ) * std.min(looks.nerves, 1);
      const quick = 1 - std.exp(-dt * std.select(d.f32(1.4), d.f32(16), wide > old.alarm));
      const bulge = std.clamp(
        (d.vec2f(left.stretch, right.stretch) - 1.06) * 1.5,
        d.vec2f(),
        d.vec2f(1),
      );
      // The face that was held gets it worst, once it flies off
      const strained = std.smoothstep(0.15, 0.4, std.max(bulge.x, bulge.y));
      const strain = std.max(strained, old.strain - dt * 2.5);
      const flung = std.saturate((speed * looks.nerves * notice.$.whirl - 3.2) * 0.4);
      const loosed = old.strain * looks.nerves * std.saturate((speed - 1) * 2);
      const giddy = std.max(flung, loosed) * (1 - notice.$.held * strained);
      // Each eye looks for itself, so they cross on a finger between them
      const toLeft = notice.$.at.xy - left.at.xy;
      const toRight = notice.$.at.xy - right.at.xy;
      const wayLeft = (toLeft / (0.12 + std.length(toLeft))) * notice.$.drawn;
      const wayRight = (toRight / (0.12 + std.length(toRight))) * notice.$.drawn;
      const idle =
        d.vec2f(
          std.sin(notice.$.seconds * 0.7 + d.f32(which) * 2.1),
          std.sin(notice.$.seconds * 0.43 + d.f32(which) * 1.3) * 0.5,
        ) *
        (0.45 * (1 - notice.$.drawn));
      const rove = std.round(idle * 3) / 3;
      const turn = 1 - std.exp(-dt * 22);
      // One that comes off the roll forgets who had its place in the ring before
      const lasting = std.select(
        old.dizzy - dt * (0.7 + 6 * notice.$.held * strained),
        d.f32(0),
        onPage < 0,
      );
      felt.$[index] = Mood({
        bulge: std.mix(old.bulge, bulge * notice.$.react, 1 - std.exp(-dt * 20)),
        alarm: std.mix(old.alarm, wide * notice.$.react, quick),
        strain,
        dizzy: std.max(lasting, giddy * notice.$.react),
        left: std.mix(old.left, std.round(wayLeft * 6) / 6 + rove, turn),
        right: std.mix(old.right, std.round(wayRight * 6) / 6 + rove, turn),
      });
    }),
  });

  /** Lays the eyes and mouth of post `column`, `line` over its print at `p`, `pixel` units wide. */
  const over = (print: d.v3f, p: d.v2f, pixel: number, column: number, line: number) => {
    'use gpu';
    const which = animalOf(column, line, d.i32(plan.$.columns));
    const looks = FACES.$[which];
    const mood = read.$[moodOf(column, line)];
    let color = d.vec3f(print);

    const right = p.x > 0;
    const side = std.select(d.f32(-1), d.f32(1), right);
    const bulge = std.select(mood.bulge.x, mood.bulge.y, right);
    const radius = looks.radius * (1 + bulge * 0.55 + mood.alarm * 0.1);
    const q = p - d.vec2f(looks.eye.x * side, looks.eye.y);
    const round = std.length(q);
    const eye = round - radius;
    // A dark rim sets the eye into the print
    color = std.mix(color, INK, std.saturate(0.5 - (eye - 0.016) / pixel));
    let ball = d.vec3f(looks.white);
    const gaze = std.select(mood.left, mood.right, right);
    const shrink = looks.pupil * (1 - 0.3 * mood.alarm + 0.45 * bulge) * looks.radius;
    const pupil = q - gaze * std.max(radius - shrink - 0.01, 0);
    const steady = std.length(pupil) - shrink;
    // Dizzy eyes turn to spirals
    const arm = std.fract(
      (round / radius) * 2.4 - std.atan2(q.y, q.x * side) / 6.2832 - notice.$.seconds * 1.6,
    );
    const spiral = (std.abs(arm - 0.5) - 0.23) * (radius / 2.4);
    const giddy = std.smoothstep(0.25, 0.4, mood.dizzy);
    ball = std.mix(
      ball,
      INK,
      std.mix(std.saturate(0.5 - steady / pixel), std.saturate(0.5 - spiral / pixel), giddy),
    );
    const glint = std.length(pupil - d.vec2f(-0.3, 0.34) * shrink) - shrink * 0.26;
    ball = std.mix(ball, WHITE, std.saturate(0.5 - glint / pixel) * (1 - giddy));

    const beat = std.fract(notice.$.seconds * 0.23 + d.f32(which) * 0.37);
    const blink =
      std.smoothstep(0.018, 0.008, std.abs(beat - 0.5)) * (1 - mood.alarm) * (1 - notice.$.drawn);
    const open = 1 - looks.droop * (1 - std.saturate(mood.alarm * 1.6));
    const lid = std.mix(open, d.f32(-1.1), blink) * radius + 0.004;
    ball = std.mix(ball, looks.lid, std.saturate(0.5 + (q.y + q.x * side * 0.12 - lid) / pixel));
    // Shut, the lids meet in a line
    const lashes = std.abs(q.y + (0.32 - (0.45 * q.x * q.x) / (radius * radius)) * radius) - 0.011;
    ball = std.mix(ball, INK, std.saturate(0.5 - lashes / pixel) * std.step(0.9, blink));
    color = std.mix(color, ball, std.saturate(0.5 - eye / pixel));

    if (looks.mouth.y > 0) {
      const m = p - d.vec2f(0, looks.mouth.x);
      const gape = std.smoothstep(0.35, 0.85, mood.alarm);
      const wide = looks.mouth.y;
      const curve = looks.smile * wide * 0.5 * ((m.x * m.x) / (wide * wide) - 0.4);
      const along = std.max(std.abs(m.x) - wide, 0);
      const shut = std.length(d.vec2f(along, m.y - curve)) - 0.015;
      const oval =
        d.vec2f(std.mix(wide, std.clamp(wide, 0.09, 0.16), 0.8), 0.17) * std.max(gape, 0.05);
      const scaled = std.length((m + d.vec2f(0, 0.05 * gape)) / oval);
      const agape = (scaled - 1) * std.min(oval.x, oval.y);
      color = std.mix(color, looks.lip, std.saturate(0.5 - shut / pixel) * (1 - gape));
      const tongue = std.length((m + d.vec2f(0, 0.05 * gape + oval.y * 0.75)) / oval) - 0.72;
      const inside = std.mix(
        hex('#5a0f22'),
        hex('#ff6b81'),
        std.saturate(0.5 - (tongue * oval.y) / pixel),
      );
      color = std.mix(color, inside, std.saturate(0.5 - agape / pixel) * std.saturate(gape * 8));
    }
    return color;
  };

  return {
    notice,
    over,
    feel(pass: TgpuComputePass) {
      feel.with(pass).dispatchWorkgroups(1);
    },
  };
}
export type Faces = ReturnType<typeof createFaces>;
