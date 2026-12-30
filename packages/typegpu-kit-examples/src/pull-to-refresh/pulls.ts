/** The finger lifts the cloth it holds towards the eye, more the farther it pulls. */
export const LIFT = { least: 0.1, most: 0.5, over: 0.9 };
/** How fast the hold follows the finger, per second, and its top speed in units per second. */
export const FOLLOW = { rate: 26, most: 16 };
/** The roll holds up to a strain, then slips by the strain past it, per second. */
export const SLIP = { strain: 0.42, rate: 22, most: 7 };
/** World units of page that have to come off the roll to refresh. */
export const ENOUGH = 0.3;
/** How dizzy a plain pull makes the animals, for a yank's 1. */
export const PLAIN = 0.42;
/** Clicks the roll makes for each row of posts. */
export const NOTCHES = 9;
/** The spring that winds the page to whole rows of posts, and its kick when let go. */
export const WIND = { stiffness: 420, damping: 17, kick: 2.6 };
/** A finger moving down this fast as it lets go, in units per second, sets the roll spinning. */
export const YANK = { speed: 3.2, spin: 9, friction: 1.35 };
/** Sideways pull that starts to take hooks off, as a share of the page's width, and all it takes. */
export const SIDEWAYS = { from: 0.2, over: 0.42, share: 0.5 };
/** Rows of posts, or height of the finger with this much page pulled out, past which every hook gives. */
export const TOO_FAR = { rows: 1.35, height: -0.68, least: 0.38 };
/** Seconds between hooks as they give, as they all give, down to a few and the last one, and as they are hooked back up. */
export const PACE = { pop: 0.055, off: 0.03, few: 0.09, last: 0.45, zip: 0.05 };
/** Hooks left from which they give slower, while the page hangs by them. */
export const FEW = 4;
/** Seconds the page takes to fall out of view, the wall to load, and the pull of a fresh page. */
export const GONE = {
  fall: 0.62,
  load: 0.25,
  weight: 2.4,
  gravity: 26,
  most: 4.8,
  whip: 1.1,
  breath: 0.7,
};
/** Seconds that the app says for that the page is a new one. */
export const NEWS = 1.2;
/** Seconds after the last touch from which the page is ironed flat, and how hard. */
export const IRON = { after: 1.1, over: 1.6, most: 5 };
