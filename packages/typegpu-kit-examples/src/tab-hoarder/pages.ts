// What the pages show: flat shapes and words, in page points from the top left, painted in order

export const PAGE = { width: 784, height: 640, bar: 72 } as const;

const INK = '#1b1730';
const PAPER = '#fffaf0';
const GREY = '#d9d2c8';
const TOMATO = '#ff5a36';
const BUTTER = '#ffc93c';
const MINT = '#35c98c';
const SKY = '#4aa8ff';
const VIOLET = '#8466ff';
const PINK = '#ff8fb8';
const TEAL = '#0d8f93';

export interface Shape {
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
  /** Top and bottom colours. */
  readonly from: string;
  readonly to: string;
  readonly radius: number;
  /** Radians, clockwise. */
  readonly angle: number;
  /** A triangle that points up, instead of a rounded box. */
  readonly peak: boolean;
}

export interface Words {
  readonly text: string;
  readonly x: number;
  readonly y: number;
  readonly em: number;
  readonly color: string;
  readonly align: 'left' | 'center' | 'right';
}

export interface Page {
  readonly shapes: readonly Shape[];
  readonly words: readonly Words[];
}

interface Extra {
  readonly to?: string;
  readonly r?: number;
  readonly angle?: number;
}

/** A page being drawn. */
function sheet(title: string, accent: string, body: string, to = body) {
  const shapes: Shape[] = [];
  const words: Words[] = [];
  const shape =
    (peak: boolean) =>
    (x: number, y: number, w: number, h: number, from: string, extra: Extra = {}) => {
      const { to: end = from, r = 0, angle = 0 } = extra;
      shapes.push({ x, y, w, h, from, to: end, radius: Math.min(r, w / 2, h / 2), angle, peak });
      return draw;
    };
  const draw = {
    box: shape(false),
    peak: shape(true),
    dot: (x: number, y: number, r: number, from: string, end = from) =>
      draw.box(x - r, y - r, r * 2, r * 2, from, { r, to: end }),
    /** Lines of text too small to read, `widths` as shares of `w`. */
    lines: (x: number, y: number, w: number, widths: readonly number[], color = GREY, gap = 26) => {
      widths.forEach((share, i) => draw.box(x, y + i * gap, w * share, 11, color, { r: 6 }));
      return draw;
    },
    say: (
      text: string,
      x: number,
      y: number,
      em: number,
      color = INK,
      align: Words['align'] = 'left',
    ) => {
      words.push({ text, x, y, em, color, align });
      return draw;
    },
    done: (): Page => ({ shapes, words }),
  };
  const { width, height, bar } = PAGE;
  draw.box(0, bar, width, height - bar, body, { to }).box(0, 0, width, bar, '#efe6d8');
  draw.box(24, 20, 32, 32, accent, { r: 9 }).dot(40, 36, 6, PAPER).say(title, 72, 36, 31);
  // The close button
  const x = CLOSE.x * width;
  const y = CLOSE.y * height;
  for (const angle of [Math.PI / 4, -Math.PI / 4])
    draw.box(x - 13, y - 2, 26, 4, INK, { r: 2, angle });
  return draw;
}

/** The close button's middle, as shares of the page from the top left. */
export const CLOSE = { x: 0.945, y: 36 / PAGE.height } as const;

const range = (count: number) => Array.from({ length: count }, (_, i) => i);

function article() {
  const s = sheet('10 signs of tab hoarding', TOMATO, PAPER);
  s.say('You have too', 48, 142, 66).say('many tabs.', 48, 212, 66, TOMATO);
  s.box(440, 270, 296, 300, BUTTER, { r: 20, to: TOMATO })
    .dot(588, 400, 74, PAPER)
    .dot(588, 400, 34, INK);
  return s.lines(48, 290, 350, [1, 0.94, 1, 0.88, 0.97, 0.5, 0, 1, 0.92, 0.7]).done();
}
function video() {
  const s = sheet('Cat vs. shelf, 10 hours', TOMATO, '#15121f');
  s.box(0, 72, 784, 430, '#3b2f6b', { to: PINK })
    .box(0, 400, 784, 34, '#7a4a35')
    .box(0, 434, 784, 68, '#5c3427');
  s.dot(392, 330, 82, INK).peak(318, 214, 62, 74, INK).peak(404, 214, 62, 74, INK);
  s.dot(362, 322, 14, BUTTER)
    .dot(422, 322, 14, BUTTER)
    .box(470, 300, 190, 26, INK, { r: 13, angle: -0.5 });
  s.box(28, 540, 728, 12, '#4a4458', { r: 6 })
    .box(28, 540, 300, 12, TOMATO, { r: 6 })
    .dot(328, 546, 15, TOMATO);
  return s.say('3:41:07 / 10:00:00', 28, 594, 27, '#cfc8dd').done();
}
function shop() {
  const s = sheet('Shoes, but cheaper', VIOLET, '#f4efff');
  range(6).forEach((i) => {
    const x = 32 + (i % 3) * 244;
    const y = 100 + Math.floor(i / 3) * 264;
    const c = [PINK, BUTTER, MINT, SKY, TOMATO, VIOLET][i]!;
    s.box(x, y, 232, 244, '#ffffff', { r: 18 }).box(x + 26, y + 90, 180, 56, c, { r: 28 });
    s.box(x + 26, y + 46, 82, 84, c, { r: 22 }).box(x + 20, y + 138, 192, 16, INK, { r: 8 });
    s.say(`$${[49, 72, 38, 95, 60, 81][i]}`, x + 26, y + 200, 36);
  });
  return s.done();
}
function map() {
  const s = sheet('The way home', MINT, '#dff0d3');
  s.box(-80, 420, 960, 130, SKY, { angle: -0.22 });
  for (const [x, y, w, h] of [
    [60, 120, 170, 120],
    [500, 110, 210, 140],
    [520, 510, 220, 100],
  ] as const)
    s.box(x, y, w, h, '#a5dba0', { r: 26 });
  for (const a of [0.2, -0.5]) s.box(-100, 330, 1000, 26, '#ffffff', { angle: a });
  s.box(300, 60, 30, 640, '#ffffff').box(560, 60, 22, 640, '#ffffff');
  s.box(306, 300, 18, 260, VIOLET, { r: 9 }).box(306, 292, 268, 18, VIOLET, { r: 9, angle: 0.0 });
  s.dot(315, 560, 22, '#ffffff')
    .dot(315, 560, 14, VIOLET)
    .peak(536, 246, 70, 70, TOMATO, { angle: Math.PI })
    .dot(571, 230, 40, TOMATO)
    .dot(571, 230, 15, PAPER);
  return s.box(32, 100, 250, 74, '#ffffff', { r: 20 }).say('4 h 12 min', 54, 138, 36).done();
}
function chat() {
  const s = sheet('Mum (9)', PINK, '#ffe7ef');
  s.box(32, 104, 440, 82, '#ffffff', { r: 30 }).say('are you eating well?', 60, 145, 38);
  s.box(32, 202, 350, 82, '#ffffff', { r: 30 }).say('call me back', 60, 243, 38);
  s.box(300, 306, 452, 82, VIOLET, { r: 30 }).say(
    'one sec, lost the tab',
    726,
    347,
    38,
    '#ffffff',
    'right',
  );
  s.box(32, 410, 190, 82, '#ffffff', { r: 30 }).say('again?', 60, 451, 38);
  return s.box(24, 548, 736, 64, '#ffffff', { r: 32 }).dot(722, 580, 23, PINK).done();
}
function code() {
  const s = sheet('why is it NaN', SKY, '#1b1730');
  const colors = [PINK, SKY, MINT, BUTTER];
  range(15).forEach((i) => {
    const indent = [0, 1, 1, 2, 2, 1, 0, 0, 1, 2, 3, 2, 1, 1, 0][i]!;
    let x = 92 + indent * 44;
    s.box(36, 104 + i * 34, 22, 12, '#4d4770', { r: 6 });
    range(1 + ((i * 7) % 4)).forEach((k) => {
      const w = 54 + ((i * 37 + k * 71) % 130);
      s.box(x, 102 + i * 34, w, 15, colors[(i + k * 3) % 4]!, { r: 7 });
      x += w + 16;
    });
  });
  return s
    .box(420, 480, 320, 100, TOMATO, { r: 18 })
    .say('NaN', 580, 530, 74, '#ffffff', 'center')
    .done();
}
function chart() {
  const s = sheet('Q3 FINAL final v7', MINT, PAPER);
  s.say('Growth', 48, 130, 56).say('+4 096 %', 736, 130, 56, MINT, 'right');
  range(8).forEach((i) =>
    s.box(56 + i * 86, 560 - 26 * 1.42 ** i, 60, 26 * 1.42 ** i + 20, i === 7 ? TOMATO : MINT, {
      r: 12,
      to: i === 7 ? PINK : TEAL,
    }),
  );
  return s.box(40, 582, 704, 5, INK).done();
}
function recipe() {
  const s = sheet('Quick bread (72 h)', BUTTER, '#fff1cf');
  s.dot(560, 350, 178, '#ffffff').dot(560, 350, 146, '#c97b3a', '#8f4f22');
  range(4).forEach((i) => s.box(470 + i * 50, 262, 16, 170, '#f6d9a0', { r: 8, angle: 0.5 }));
  s.say('Step 1', 44, 150, 60, TOMATO).say('Wait.', 44, 222, 60);
  return s.lines(44, 300, 280, [1, 0.8, 0.95, 0.6, 0, 1, 0.9, 0.75], '#e4c98c').done();
}
function calendar() {
  const s = sheet('December', TOMATO, '#ffffff');
  range(35).forEach((i) => {
    const [x, y] = [36 + (i % 7) * 103, 104 + Math.floor(i / 7) * 104];
    s.box(x, y, 95, 96, i === 29 ? TOMATO : '#f3eee6', { r: 14 });
    s.say(`${(i % 31) + 1}`, x + 14, y + 28, 30, i === 29 ? '#ffffff' : INK);
    if ((i * 5) % 3 === 0)
      s.box(x + 12, y + 58, 70, 20, [SKY, MINT, VIOLET, PINK][i % 4]!, { r: 8 });
  });
  return s.done();
}
function photo() {
  const s = sheet('IMG_0427', SKY, '#ff9a5c', '#ffd98a');
  s.dot(520, 300, 84, '#fff3c4')
    .peak(-60, 220, 520, 330, VIOLET, { to: '#4a3aa8' })
    .peak(260, 280, 620, 300, '#5b48c9', { to: '#33277d' });
  s.box(0, 500, 784, 140, TEAL, { to: '#0a4d63' });
  range(5).forEach((i) => s.box(470 - i * 8, 520 + i * 22, 100 + i * 16, 8, '#ffd98a', { r: 4 }));
  return s.done();
}
function inbox() {
  const s = sheet('Inbox (14 203)', SKY, '#ffffff');
  range(7).forEach((i) => {
    const y = 96 + i * 76;
    s.box(24, y, 736, 66, i < 3 ? '#e4f1ff' : '#f6f2ec', { r: 14 }).dot(
      66,
      y + 33,
      21,
      [TOMATO, MINT, VIOLET, BUTTER, PINK, SKY, TEAL][i]!,
    );
    s.lines(
      108,
      y + 16,
      520,
      [0.35 + ((i * 3) % 4) * 0.09, 0.85 - ((i * 5) % 3) * 0.12],
      i < 3 ? INK : '#b9b1a6',
      22,
    );
  });
  return s.done();
}
function lost() {
  const s = sheet('Page not found', GREY, VIOLET, '#5a3df0');
  s.say('404', 392, 300, 260, '#ffffff', 'center');
  return s.say('It was open a second ago', 392, 500, 42, '#ddd4ff', 'center').done();
}
function weather() {
  const s = sheet('Rain at 5?', SKY, SKY, '#bfe3ff');
  s.dot(560, 230, 80, BUTTER)
    .dot(470, 310, 70, '#ffffff')
    .dot(560, 290, 92, '#ffffff')
    .dot(650, 320, 62, '#ffffff')
    .box(420, 310, 290, 72, '#ffffff', { r: 36 });
  s.say('19°', 48, 230, 190, '#ffffff');
  range(6).forEach((i) =>
    s
      .box(40 + i * 120, 460, 104, 140, '#ffffff', { r: 22 })
      .dot(92 + i * 120, 510, 24, i > 3 ? SKY : BUTTER)
      .box(66 + i * 120, 560, 52, 12, GREY, { r: 6 }),
  );
  return s.done();
}
function search() {
  const s = sheet('how to close tabs', BUTTER, '#ffffff');
  s.box(48, 110, 688, 84, '#ffffff', { r: 42 })
    .box(48, 110, 688, 84, '#efe9df', { r: 42 })
    .say('how to close tabs', 88, 152, 42)
    .dot(690, 152, 28, SKY);
  range(4).forEach((i) =>
    s
      .box(48, 236 + i * 96, 330 + ((i * 97) % 190), 20, VIOLET, { r: 9 })
      .lines(48, 270 + i * 96, 640, [0.95, 0.6], GREY, 22),
  );
  return s.done();
}
function playlist() {
  const s = sheet('Deep focus mix', MINT, '#0d3b3e', '#0a2430');
  s.box(48, 112, 300, 300, PINK, { r: 28, to: VIOLET })
    .dot(198, 262, 100, INK)
    .dot(198, 262, 34, BUTTER)
    .dot(198, 262, 8, INK);
  s.say('Songs to', 392, 190, 62, '#ffffff')
    .say('lose tabs to', 392, 262, 62, '#ffffff')
    .lines(392, 340, 300, [0.8, 0.5], '#4f8a8c');
  s.box(48, 470, 688, 12, '#2b6265', { r: 6 }).box(48, 470, 240, 12, MINT, { r: 6 });
  return s
    .dot(392, 556, 46, MINT)
    .peak(370, 534, 50, 44, INK, { angle: Math.PI / 2 })
    .dot(262, 556, 20, '#4f8a8c')
    .dot(522, 556, 20, '#4f8a8c')
    .done();
}
function form() {
  const s = sheet('Renew your passport', TEAL, '#e6f4f3');
  range(4).forEach((i) =>
    s
      .box(48, 112 + i * 96, 200, 13, TEAL, { r: 6 })
      .box(48, 136 + i * 96, 688, 52, '#ffffff', { r: 12 }),
  );
  return s
    .box(48, 520, 688, 78, TEAL, { r: 20 })
    .say('Step 1 of 38', 392, 559, 42, '#ffffff', 'center')
    .done();
}
function flights() {
  const s = sheet('Flights to anywhere', VIOLET, '#2a1f6e', '#ff8a6b');
  s.dot(600, 220, 70, '#ffe3a8')
    .box(60, 470, 260, 40, '#6a4fc0', { r: 20 })
    .box(180, 440, 180, 44, '#7d62d2', { r: 22 });
  s.peak(270, 150, 190, 330, '#ffffff', { angle: 1.05, to: '#d9d0ff' }).peak(
    296,
    236,
    74,
    300,
    '#a392f0',
    { angle: 1.05 },
  );
  return s.say('just looking', 48, 576, 56, '#ffffff').done();
}
function plant() {
  const s = sheet('Is my plant dead', MINT, '#e9f7dc');
  s.box(380, 250, 14, 210, '#5f8f3a', { r: 7 });
  for (const [x, y, a] of [
    [250, 250, 0.5],
    [392, 200, -0.6],
    [262, 340, 0.2],
    [396, 310, -0.25],
  ] as const)
    s.box(x, y, 150, 66, MINT, { r: 33, angle: a, to: '#1f8a55' });
  s.box(300, 440, 176, 150, TOMATO, { r: 20, to: '#c23a1c' }).box(284, 430, 208, 42, '#ff7a59', {
    r: 14,
  });
  return s.say('yes', 640, 520, 96, TOMATO, 'center').done();
}
function wiki() {
  const s = sheet('List of lists of lists', GREY, '#ffffff');
  s.say('List of lists', 44, 136, 60)
    .box(44, 180, 696, 4, INK)
    .box(520, 210, 220, 260, '#f0ece4', { r: 10 })
    .dot(630, 310, 70, SKY, TEAL);
  return s
    .lines(
      44,
      212,
      440,
      [1, 0.94, 0.97, 0.5, 0, 1, 0.9, 1, 0.7, 0, 1, 0.94, 0.86, 0.95, 0.4],
      '#c3bcb1',
    )
    .done();
}
function expired() {
  const s = sheet('Session expired', BUTTER, BUTTER, '#ff9f3c');
  s.box(190, 130, 404, 440, '#ffffff', { r: 36 })
    .dot(392, 240, 60, INK)
    .box(350, 232, 84, 70, INK, { r: 12 })
    .dot(392, 254, 14, BUTTER);
  return s
    .say('Who are you?', 392, 360, 48, INK, 'center')
    .box(232, 410, 320, 48, '#f1ece3', { r: 14 })
    .box(232, 480, 320, 56, TOMATO, { r: 18 })
    .done();
}
function budget() {
  const s = sheet('Budget (do not open)', MINT, '#ffffff');
  range(60).forEach((i) => {
    const [x, y] = [24 + (i % 5) * 148, 92 + Math.floor(i / 5) * 45];
    s.box(x, y, 144, 41, i < 5 ? MINT : i % 5 === 4 ? '#ffe0d8' : '#f4f0e9').box(
      x + 14,
      y + 14,
      50 + ((i * 41) % 62),
      12,
      i % 5 === 4 ? TOMATO : '#a49c90',
      { r: 6 },
    );
  });
  return s.done();
}
function sale() {
  const s = sheet('ENDS TODAY', TOMATO, TOMATO, '#ff2f6a');
  range(7).forEach((i) => s.box(-60 + i * 150, 40, 44, 700, '#ff7a59', { angle: 0.4 }));
  s.box(0, 0, 784, 72, '#efe6d8')
    .box(24, 20, 32, 32, TOMATO, { r: 9 })
    .box(727, 34, 28, 4, INK, { angle: 0.785 })
    .box(727, 34, 28, 4, INK, { angle: -0.785 });
  return s
    .say('-70 %', 392, 300, 210, '#ffffff', 'center')
    .say('since 2011', 392, 470, 62, BUTTER, 'center')
    .done();
}
function game() {
  const s = sheet('Just one more level', VIOLET, '#7fd6ff', '#d5f4ff');
  s.box(0, 520, 784, 120, MINT).box(0, 520, 784, 22, '#1f8a55');
  range(3).forEach((i) =>
    s
      .box(150 + i * 190, 400 - i * 90, 150, 40, '#a5623a', { r: 8 })
      .dot(225 + i * 190, 356 - i * 90, 22, BUTTER, '#f09a1a'),
  );
  s.box(70, 446, 64, 76, TOMATO, { r: 18 }).dot(92, 474, 7, INK).dot(116, 474, 7, INK);
  return s.dot(640, 150, 34, '#ffffff').dot(690, 160, 44, '#ffffff').done();
}
function blank() {
  const s = sheet('New tab', GREY, '#fff3e6', '#ffe1ea');
  s.box(142, 200, 500, 80, '#ffffff', { r: 40 }).dot(186, 240, 15, GREY);
  range(4).forEach((i) =>
    s.box(150 + i * 126, 350, 104, 104, [TOMATO, BUTTER, MINT, SKY][i]!, { r: 28 }),
  );
  return s.done();
}

export const pages: readonly Page[] = [
  blank(),
  playlist(),
  article(),
  video(),
  shop(),
  map(),
  chat(),
  code(),
  chart(),
  recipe(),
  calendar(),
  photo(),
  inbox(),
  lost(),
  weather(),
  search(),
  form(),
  flights(),
  plant(),
  wiki(),
  expired(),
  budget(),
  sale(),
  game(),
];
/** Pages with a part in the story: a tab just opened, and one that plays music. */
export const BLANK = 0;
