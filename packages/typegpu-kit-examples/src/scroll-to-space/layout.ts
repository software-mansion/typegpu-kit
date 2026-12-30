import { d } from 'typegpu';
import { placeCookie } from './cookie.ts';
import { EYE, FOV, heightAt, PAGE, SCREEN, shiftAt, STOPS } from './page.ts';
import { GEESE, ITEMS, type Items } from './props.ts';
import type { Ride } from './ride.ts';
import { BANNER_BUTTONS, FOOTER_BUTTON, GAP, THICK } from './slabs.ts';
import { GLASS } from './snack.ts';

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

/** What presses and falls have stirred up: seconds of splash, and buttons down from 0 to 1. */
export interface Stirred {
  splash: number;
  footer: number;
  banner: number;
  /** How far the button beside Accept is pressed. */
  float: number;
  /** How weightless the page is after that, 0 to 1. */
  drift: number;
  shake: number;
  /** Where the cookie was, and how far it had rolled, as it reached the glass. */
  drop: number;
  roll: number;
}

/** Puts everything on the page where it is for a page scrolled so far, `time` seconds in. */
export function place(items: Items, layout: Layout, ride: Ride, time: number, state: Stirred) {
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

  const milk = street(ITEMS.milk, narrow ? half * 0.62 : 6.7 * k, 0, -PAGE + 2);
  milk.scale = narrow ? 0.66 : 1.12;
  milk.position.y += GLASS.middle * milk.scale;
  milk.time = state.splash;
  // Its box grows with the crown
  milk.size = state.splash > 0 ? d.vec4f(5.4, 6, 0, 0) : d.vec4f(1.25, 2.05, 0, 0);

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
    const pace = 3 * Math.sin(time * 0.17 - 0.6);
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
    // A tall page makes room for the cookie
    narrow ? 0.34 * half * ride.company : half * 0.42,
    (narrow ? 0.6 : 1.4) + 0.18 * Math.sin(time * 0.7),
    -PAGE + 0.5,
  );
  frog.scale = narrow ? 0.86 : 1.5;
  turn(ITEMS.frog, -0.28 + 0.24 * Math.sin(time * 0.31), 0.02, 0.035 * Math.sin(time * 0.53));
  // One slow blink as the page passes, and the rest when he likes; a falling cookie lifts his scarf
  const met = ride.mode === 'climb' ? (at - STOPS.frog - 0.08) / 0.09 : 4 * Math.sin(time * 0.6);
  frog.pressed = Math.exp(-(met * met));
  const near = ride.falling >= 0 ? Math.max(1 - Math.abs(at - STOPS.frog + 0.3) / 1.1, 0) : 0;
  const above = ((at - STOPS.frog) * SCREEN) / 9 + 0.4;
  frog.size = d.vec4f(near, near && -0.9, near && Math.min(Math.max(above, -0.8), 0.8), 0);
  if (near) frog.pressed = -0.25;

  const station = put(ITEMS.station, STOPS.station, 0, narrow ? 0 : -0.6, -PAGE - 2);
  station.scale = narrow ? 0.52 : 1.22;
  turn(ITEMS.station, 0.55 + time * 0.03, 0.42, 0.24 + 0.02 * Math.sin(time * 0.2));

  // Whoever chooses to float sees the header and the banner tumble for a while
  const { drift } = state;
  const loose = drift * Math.sin(drift * 5);
  const sway = Math.sin(time * 0.6);
  const header = put(ITEMS.header, STOPS.top, 0, 5.2);
  header.size = d.vec4f(
    ...(layout.header.half as [number, number]),
    ...(layout.header.button as [number, number]),
  );
  turn(
    ITEMS.header,
    0.045 * sway - loose * 0.12,
    0.06 + 0.02 * Math.sin(time * 0.43),
    0.012 * Math.sin(time * 0.5) + loose * 0.1,
  );
  const banner = put(
    ITEMS.banner,
    STOPS.top,
    0,
    (narrow ? -1.6 : -2.1) + 0.1 * Math.sin(time * 0.7) + drift * 0.7,
    -PAGE + 1,
  );
  banner.size = d.vec4f(
    ...(layout.banner.half as [number, number]),
    ...(layout.banner.button as [number, number]),
  );
  banner.time = state.banner - state.float;
  turn(
    ITEMS.banner,
    -0.07 * Math.sin(time * 0.5) + loose * 0.35,
    0.05 * Math.sin(time * 0.62) + 0.03,
    0.02 * Math.sin(time * 0.41) - loose * 0.3,
  );

  // Words between the slabs hang from the top of the page
  put(ITEMS.page, STOPS.top, 0, 0);
  placeCookie(items, layout, ride, time, state);
}

/** Where the buttons are in the world, for a hand to find. */
export function buttonOf(items: Items, layout: Layout, name: 'top' | 'accept' | 'float') {
  const item = items.values[name === 'top' ? ITEMS.footer : ITEMS.banner]!;
  const [x, wide] = (name === 'top' ? layout.footer.button : layout.banner.button) as [
    number,
    number,
  ];
  const beside = name === 'float' ? 2 * wide + GAP : 0;
  const y = name === 'top' ? FOOTER_BUTTON : BANNER_BUTTONS;
  const { position, right, up, forward } = item;
  const [a, b] = [x + beside, y];
  return {
    x: position.x + right.x * a + up.x * b + forward.x * THICK,
    y: position.y + right.y * a + up.y * b + forward.y * THICK,
    z: position.z + right.z * a + up.z * b + forward.z * THICK,
    wide,
    tall: name === 'top' ? 1 : 0.65,
  };
}
