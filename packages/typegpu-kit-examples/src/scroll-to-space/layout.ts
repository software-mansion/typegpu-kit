import { d } from 'typegpu';
import { EYE, FOV, heightAt, PAGE, SCREEN, shiftAt, STOPS } from './page.ts';
import { GEESE, ITEMS, type Items } from './props.ts';
import type { Ride } from './ride.ts';
import { GLASS } from './snack.ts';
import { BANNER_BUTTONS, FOOTER_BUTTON, GAP, THICK } from './slabs.ts';

/** Metres in front of the page that the cookie falls. */
const NEARER = 4.5;

const ease = (from: number, to: number, x: number) => {
  const t = Math.min(Math.max((x - from) / (to - from), 0), 1);
  return t * t * (3 - 2 * t);
};

/** Sizes of everything on the page for a screen of some shape, in metres. */
export function layOut(aspect: number) {
  const across = Math.tan(FOV / 2) * PAGE * aspect;
  const narrow = aspect < 0.9;
  // The scroll bar covers the last of the width
  const half = Math.min(across - 0.55, 9.4);
  const k = narrow ? 0.62 : Math.min(1, half / 8.6);
  const footer = narrow
    ? { half: [half - 0.1, 2.35], button: [0, half - 0.45] }
    : { half: [7.5 * k, 2.35], button: [3.75 * k, 3.2 * k] };
  const banner = narrow
    ? { half: [half - 0.25, 1.95], button: [-half * 0.5 + 0.08, half * 0.5 - 0.42] }
    : { half: [5.4 * k, 1.95], button: [-0.55 * k, 1.75 * k] };
  const header = narrow
    ? { half: [half - 0.25, 0.78], button: [half - 1.4, 0.85] }
    : { half: [Math.min(half - 0.4, 8.4), 0.78], button: [Math.min(half - 0.4, 8.4) - 1.6, 1.25] };
  return { across, half, narrow, k, footer, banner, header };
}
export type Layout = ReturnType<typeof layOut>;

/** Puts everything on the page where it is for a page scrolled so far, `time` seconds in. */
export function place(
  items: Items,
  layout: Layout,
  ride: Ride,
  time: number,
  state: { splash: number; footer: number; banner: number; shake: number },
) {
  const { values, turn } = items;
  const { narrow, k, half } = layout;
  const at = ride.at;
  const middle = shiftAt(at);
  const metres = heightAt(at);
  const put = (item: number, stop: number, x: number, y: number, z = -PAGE) => {
    const value = values[item]!;
    const share = -z / PAGE;
    value.position = d.vec3f(x * share, ((stop - at) * SCREEN + middle + y) * share, z);
    value.height = heightAt(stop) / 1000;
    value.time = time;
    return value;
  };

  // What stands in the street stays there
  const street = (item: number, x: number, y: number, z: number) => {
    const value = values[item]!;
    value.position = d.vec3f(x, at > 3 ? -1e4 : y - metres, z);
    value.height = EYE / 1000;
    return value;
  };
  const footer = street(ITEMS.footer, narrow ? 0 : -1.35 * k, layout.footer.half[1]! + 0.02, -PAGE);
  footer.size = d.vec4f(
    ...(layout.footer.half as [number, number]),
    ...(layout.footer.button as [number, number]),
  );
  footer.time = state.footer;

  const glassX = narrow ? half * 0.62 : 6.5 * k;
  const milk = street(ITEMS.milk, glassX, 0, -PAGE + 2);
  milk.scale = narrow ? 0.66 : 1.12;
  milk.time = state.splash;
  // Its box grows with the crown
  milk.size = state.splash > 0 ? d.vec4f(5.2, 7.2, 0, 0) : d.vec4f(1.25, 2.8, 0, 0);

  // The kite tugs at its string
  const tug = Math.sin(time * 1.3);
  const kite = put(
    ITEMS.kite,
    STOPS.kite,
    narrow ? 0.4 : half * 0.46,
    (narrow ? -1 : 1.1) + 0.35 * tug,
    -PAGE + 1,
  );
  kite.scale = narrow ? 0.85 : 1.15;
  turn(
    ITEMS.kite,
    -0.35 + 0.18 * Math.sin(time * 0.9),
    -0.32 + 0.1 * tug,
    -0.3 + 0.14 * Math.sin(time * 1.7),
  );

  for (let g = 0; g < GEESE; g++) {
    // Seven in a V, drawn from the farthest to the nearest
    const wing = Math.abs(g - 3);
    const flank = Math.sign(3 - g);
    const pace = ((time * 0.5 + 2.6) % 14) - 7;
    const goose = put(
      ITEMS.geese + g,
      STOPS.geese,
      (narrow ? 0.52 : 1) * (2.6 - wing * 2.05) + pace * (narrow ? 0.1 : 0.25),
      (narrow ? -0.6 : 1.5) +
        flank * wing * (narrow ? 0.72 : 1.3) +
        0.12 * Math.sin(time * 1.1 + g * 1.9),
      -PAGE + 1 - flank * wing * 0.9,
    );
    goose.scale = narrow ? 0.54 : 0.98;
    goose.time = time + g * 0.37;
    turn(ITEMS.geese + g, 0.22, -0.16, 0.06);
  }

  const plane = put(
    ITEMS.plane,
    STOPS.plane,
    (narrow ? -0.4 : -0.6) + Math.sin(time * 0.35) * 0.8,
    -0.7 + 0.16 * Math.sin(time * 0.8),
    -PAGE - 1,
  );
  plane.scale = narrow ? 0.72 : 1.42;
  turn(ITEMS.plane, 0.5, 0.36, 0.09 + 0.03 * Math.sin(time * 0.6));

  const frog = put(
    ITEMS.frog,
    STOPS.frog,
    narrow ? 0 : half * 0.42,
    0.2 + 0.18 * Math.sin(time * 0.7),
    -PAGE + 0.5,
  );
  frog.scale = narrow ? 0.86 : 1.5;
  turn(ITEMS.frog, -0.28 + 0.24 * Math.sin(time * 0.31), 0.02, 0.035 * Math.sin(time * 0.53));

  const station = put(ITEMS.station, STOPS.station, 0, narrow ? 0 : -0.6, -PAGE - 2);
  station.scale = narrow ? 0.52 : 1.22;
  turn(ITEMS.station, 0.55 + time * 0.03, 0.42, 0.24 + 0.02 * Math.sin(time * 0.2));

  const sway = Math.sin(time * 0.6);
  const header = put(ITEMS.header, STOPS.top, 0, 5.2);
  header.size = d.vec4f(
    ...(layout.header.half as [number, number]),
    ...(layout.header.button as [number, number]),
  );
  turn(
    ITEMS.header,
    0.045 * sway,
    0.06 + 0.02 * Math.sin(time * 0.43),
    0.012 * Math.sin(time * 0.5),
  );
  const banner = put(
    ITEMS.banner,
    STOPS.top,
    0,
    (narrow ? -1.6 : -2.1) + 0.1 * Math.sin(time * 0.7),
    -PAGE + 1,
  );
  banner.size = d.vec4f(
    ...(layout.banner.half as [number, number]),
    ...(layout.banner.button as [number, number]),
  );
  banner.time = state.banner;
  turn(
    ITEMS.banner,
    -0.07 * Math.sin(time * 0.5),
    0.05 * Math.sin(time * 0.62) + 0.03,
    0.02 * Math.sin(time * 0.41),
  );

  // Words between the slabs hang from the top of the page
  put(ITEMS.page, STOPS.top, 0, 0);

  // The cookie waits at the banner, comes along on every fall, and ends in the milk
  const cookie = values[ITEMS.cookie]!;
  const { falling } = ride;
  const homeX = narrow ? half - 1.1 : -layout.banner.half[0]! + 1.62 * k;
  const homeY = narrow ? 2.2 : 0;
  const homeZ = -PAGE + 1 + THICK + 0.42;
  const home = [banner.position.x + homeX, banner.position.y + homeY, homeZ] as const;
  cookie.pressed = ride.heat;
  cookie.height = metres / 1000;
  cookie.time = time;
  const size = narrow ? 0.85 : 1.25 * k;
  if (ride.mode === 'splash') {
    const sunk =
      GLASS.milk * milk.scale -
      0.12 +
      0.14 * Math.sin(Math.min(state.splash, 3) * 9) * Math.exp(-state.splash * 2.5);
    const bob = ease(0, 0.12, ride.since);
    cookie.scale = 0.8 * milk.scale;
    cookie.position = d.vec3f(glassX, sunk + 0.35 - metres + (1 - bob) * 6, milk.position.z);
    turn(ITEMS.cookie, 0.5, -0.5, 0.45);
  } else {
    // Until it joins the fall, and once a hand stops it, it is on its way from or to the banner
    const join = ease(0, 1, ride.company);
    const beside = ride.falling < 0 ? time : falling;
    const z = -PAGE + NEARER;
    const share = -z / PAGE;
    const goal = [
      0.35 * Math.sin(beside * 1.9),
      (middle + 0.4 + 0.5 * Math.sin(beside * 1.3)) * share,
      z,
    ] as const;
    const start = [home[0], Math.min(home[1] + join * 1.5, goal[1] + 11), home[2]] as const;
    // Over the last of the fall it finds the glass
    const aim = falling >= 0 ? ease(1.7, 0, at) : 0;
    const x = start[0] + (goal[0] - start[0]) * join;
    const y = start[1] + (goal[1] - start[1]) * join;
    const depth = start[2] + (goal[2] - start[2]) * join;
    cookie.position = d.vec3f(x + (glassX - x) * aim, y, depth + (milk.position.z - depth) * aim);
    cookie.scale = size * (1 + 0.12 * join) * (1 - aim) + 0.8 * milk.scale * aim;
    // It wheels as it falls, its face to the eye
    turn(
      ITEMS.cookie,
      0.25 + 0.25 * Math.sin(time * 1.4),
      0.1 - join * (0.42 + 0.14 * Math.sin(time * 2.3)),
      time * 0.35 + spin(falling),
    );
  }
  // Which way is down in its own plane, for its front to glow
  cookie.size = d.vec4f(-cookie.right.y, -cookie.up.y, ride.char, 0);
}

/** Radians that the cookie has rolled `falling` seconds into a fall. */
const spin = (falling: number) => 1.1 * Math.max(falling, 0) ** 1.5;

/** Where the buttons are in the world, for a hand to find. */
export function buttonOf(items: Items, layout: Layout, name: 'top' | 'accept' | 'float') {
  const item = items.values[name === 'top' ? ITEMS.footer : ITEMS.banner]!;
  const [x, wide] = (name === 'top' ? layout.footer.button : layout.banner.button) as [
    number,
    number,
  ];
  const beside = name === 'float' ? 2 * wide + GAP : 0;
  const y = name === 'top' ? FOOTER_BUTTON : BANNER_BUTTONS;
  return {
    x: item.position.x + x + beside,
    y: item.position.y + y,
    z: item.position.z + THICK,
    wide,
    tall: name === 'top' ? 1 : 0.65,
  };
}
