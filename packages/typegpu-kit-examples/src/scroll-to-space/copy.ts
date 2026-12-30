import { d } from 'typegpu';
import type { Layout } from './layout.ts';
import { SCREEN, STOPS } from './page.ts';
import { ITEMS } from './props.ts';
import { BANNER_BUTTONS, FOOTER_BUTTON, GAP, RAISED, THICK } from './slabs.ts';
import type { Word } from './words.ts';

const NAVY = d.vec3f(0.012, 0.026, 0.06);
const PALE = d.vec3f(0.95, 0.93, 0.88);
const WHITE = d.vec3f(1.05, 1.04, 1);
const INK_Z = THICK + 0.02;
const ON_BUTTON = THICK + RAISED * 1.02;
/** Every word on the page. `dark` draws those between the slabs in ink, for
 * a bright sky, and `sunny` those over the clouds. */
export function wordsOf(layout: Layout, dark: boolean, sunny: boolean): Word[] {
  const { narrow, k, half, footer, banner, header } = layout;
  const words: Word[] = [];
  const [fx, fy] = footer.half as [number, number];
  const [button] = footer.button as [number, number];
  const on = (
    item: number,
    text: string,
    x: number,
    y: number,
    em: number,
    more: Partial<Word> = {},
  ) => words.push({ text, item, at: [x, y, INK_Z], em, color: NAVY, ...more });

  const big = narrow ? 0.65 : 0.88 * k;
  on(ITEMS.footer, 'Back to top', button, FOOTER_BUTTON, big, {
    at: [button + 0.62 * (narrow ? 1 : k), FOOTER_BUTTON, ON_BUTTON],
    color: d.vec3f(0.96, 0.92, 0.85),
    align: 'center',
  });
  const left = -fx + 0.7;
  if (narrow) {
    on(ITEMS.footer, 'Upsy', left - 0.2, fy - 0.55, 0.62);
  } else {
    on(ITEMS.footer, 'Upsy', left, fy - 1.05, 1.25 * k);
    const columns = [
      ['Product', 'Up', 'Up Pro', 'Down (beta)'],
      ['Company', 'About', 'Careers', 'Gravity'],
    ];
    columns.forEach((column, c) => {
      column.forEach((text, r) => {
        on(
          ITEMS.footer,
          text,
          left + (3.3 + c * 2.25) * k,
          fy - 0.75 - r * 0.56,
          (r ? 0.34 : 0.37) * Math.max(k, 0.8),
          {
            color: r ? d.vec3f(0.11, 0.12, 0.14) : NAVY,
          },
        );
      });
    });
    on(ITEMS.footer, 'Things go up.', left, fy - 2.15, 0.44 * k, {
      color: d.vec3f(0.11, 0.12, 0.14),
    });
  }
  on(
    ITEMS.footer,
    narrow ? 'All rights reversed.' : 'Upsy Inc. All rights reversed.',
    left - (narrow ? 0.2 : 0),
    -fy + 0.55,
    narrow ? 0.34 : 0.36,
    {
      color: d.vec3f(0.13, 0.13, 0.14),
    },
  );

  const page = (
    text: string,
    stop: number,
    x: number,
    y: number,
    em: number,
    ink: d.v3f,
    more: Partial<Word> = {},
  ) =>
    words.push({
      text,
      item: ITEMS.page,
      at: [x, (stop - STOPS.top) * SCREEN + y, 0],
      em,
      color: ink,
      lit: false,
      ...more,
    });
  const low = dark ? NAVY : WHITE;
  const side = narrow ? 0 : -half + 0.7;
  const align = narrow ? 'center' : 'left';
  const large = narrow ? 0.98 : 1.75 * k;
  page('No strings\nattached.', STOPS.kite, side, narrow ? 4.2 : 0.6, large, low, { align });
  page(
    narrow ? 'Painless\nmigration.' : 'Painless migration.',
    STOPS.geese,
    0,
    narrow ? 5 : -4.6,
    large,
    low,
    { align: 'center' },
  );
  page(
    narrow ? 'Cloud-\nnative.' : 'Cloud-native.',
    STOPS.clouds,
    0,
    0,
    large * 1.35,
    sunny ? NAVY : WHITE,
    {
      align: 'center',
    },
  );
  page(
    narrow ? 'Not a\nlanding\npage.' : 'Not a landing page.',
    STOPS.plane,
    0,
    narrow ? -4.6 : 4.3,
    large,
    WHITE,
    { align: 'center' },
  );
  page('Zero\npressure.', STOPS.frog, side, narrow ? -5.7 : -3.4, large, WHITE, { align });
  page(
    'You have reached the edge\nof our service area.',
    STOPS.edge,
    0,
    1.15,
    large * (narrow ? 0.5 : 0.56),
    WHITE,
    {
      align: 'center',
    },
  );
  page(
    '- - - - - - - - - - - - - - - - - - - - - - -',
    STOPS.edge,
    0,
    -0.9,
    narrow ? 0.42 : 0.9,
    d.vec3f(0.55, 0.66, 0.85),
    { align: 'center' },
  );
  page(
    narrow ? 'Up since\n2000.' : 'Up since 2000.',
    STOPS.station,
    0,
    narrow ? 5 : 5.4,
    large * 0.9,
    WHITE,
    { align: 'center' },
  );
  page(
    'You made it\nto the top.',
    STOPS.top,
    0,
    narrow ? 3.1 : 2.45,
    narrow ? 1.1 : 1.55 * k,
    WHITE,
    { align: 'center' },
  );

  const [hx] = header.half as [number, number];
  on(ITEMS.header, 'Upsy', -hx + 0.55, 0, 0.8);
  if (!narrow) {
    ['Pricing', 'Docs', 'Oxygen'].forEach((text, i) => {
      on(ITEMS.header, text, hx - 9.3 + [0, 2.35, 4][i]!, 0, 0.44);
    });
  }
  on(ITEMS.header, 'Log in', header.button[0]!, 0, narrow ? 0.4 : 0.46, {
    at: [header.button[0]!, 0, ON_BUTTON],
    color: PALE,
    align: 'center',
  });

  const [bx] = banner.half as [number, number];
  const [accept, reach] = banner.button as [number, number];
  const text = narrow ? 0.46 : 0.68 * k;
  on(ITEMS.banner, 'This site uses gravity.', narrow ? -bx + 0.45 : accept - reach, 0.85, text);
  on(
    ITEMS.banner,
    'We need it for basic falling.',
    narrow ? -bx + 0.45 : accept - reach,
    0.2,
    text * 0.6,
    {
      color: d.vec3f(0.13, 0.13, 0.14),
    },
  );
  on(ITEMS.banner, 'Accept', accept, BANNER_BUTTONS, narrow ? 0.5 : 0.6 * k, {
    at: [accept, BANNER_BUTTONS, ON_BUTTON],
    color: d.vec3f(0.96, 0.92, 0.85),
    align: 'center',
  });
  on(ITEMS.banner, 'Float', accept + 2 * reach + GAP, BANNER_BUTTONS, narrow ? 0.5 : 0.6 * k, {
    at: [accept + 2 * reach + GAP, BANNER_BUTTONS, ON_BUTTON - 0.06],
    align: 'center',
  });
  return words;
}
