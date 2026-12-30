import { d } from 'typegpu';

/** Particles the cloth's buffers hold, whatever shape the surface gives it. */
export const CAPACITY = 41_000;
/** Most particles across, which hold the hooks, and most columns of posts. */
export const ACROSS = 256;
export const MOST_COLUMNS = 5;

/** World units the app bar is tall; the view is 2 units tall at the cloth. */
const BAR = 0.17;
/** World units the cloth goes on past the view's sides and below it. */
const BESIDE = 0.08;
const BELOW = 0.22;
/** Space between posts, on wide and narrow views, and the width a column of posts aims at. */
const GAP = { wide: 0.06, narrow: 0.045 };
const COLUMN = 1.06;
/** A post's height for its width: the portrait, then the line with its name. */
export const POST = { width: 1, portrait: 0.92, height: 1.1 };
/** Finest spacing of the particles in world units. */
const FINEST = 0.0125;
/** Rows of cloth kept on the roll past one row of posts. */
const SPARE = 6;

/** The cloth's grid and the feed printed on it, in world units with the view's middle at 0. */
export const Layout = d.struct({
  /** Particles across and down. */
  size: d.vec2u,
  /** Rows of particles that one row of posts takes. */
  turn: d.u32,
  /** Columns of posts. */
  columns: d.u32,
  spacing: d.f32,
  /** Height the cloth comes out of the app bar at. */
  slot: d.f32,
  /** Length of cloth on the roll when no more has been pulled out than at rest. */
  rolled: d.f32,
  /** Height of a row of posts with the space after it, and a post's width. */
  pitch: d.f32,
  post: d.f32,
  gap: d.f32,
  /** Half the view's width, and half the cloth's. */
  half: d.f32,
  reach: d.f32,
});
export type Layout = d.Infer<typeof Layout>;

/** What the frame does to the cloth, eased across the frame's substeps. */
export const Pull = d.struct({
  /** Where the finger was and is, and its hold from 0 to 1. */
  handFrom: d.vec3f,
  hold: d.f32,
  handTo: d.vec3f,
  /** Substeps this frame runs. */
  substeps: d.f32,
  /** A push on the cloth: its middle, speed and radius. */
  poke: d.vec4f,
  /** Length pulled off the roll beyond the rest, before and after the frame. */
  fedFrom: d.f32,
  fedTo: d.f32,
  /** Counts frames, so the substep counter starts again. */
  serial: d.u32,
  /** Where row 0 lies in the ring of rows. */
  origin: d.u32,
  /** Rows from the top to put back on the roll at once, and rows the grip moved down by. */
  fresh: d.u32,
  moved: d.f32,
  /** Pull towards the flat page, per second. */
  ironing: d.f32,
  /** Speed of the draught, and seconds since the start. */
  wind: d.f32,
  seconds: d.f32,
  /** Scales the cloth's weight. */
  weight: d.f32,
  /** Scales how far the knit gives. */
  give: d.f32,
});

/** Fits the feed and its cloth to a view `aspect` times as wide as it is tall. */
export function layoutFor(aspect: number): Layout {
  const half = Math.min(Math.max(aspect, 0.3), 3.2);
  const gap = half < 0.8 ? GAP.narrow : GAP.wide;
  const columns = Math.min(Math.max(Math.round((half * 2) / COLUMN + 0.1), 1), MOST_COLUMNS);
  const post = (half * 2 - gap * (columns + 1)) / columns;
  const pitch = post * POST.height + gap;

  const slot = 1 - BAR;
  const reach = half + BESIDE;
  const hanging = slot + 1 + BELOW;
  const area = reach * 2 * (hanging + pitch);
  const even = Math.max(Math.sqrt(area / (CAPACITY * 0.94)), FINEST, (reach * 2) / (ACROSS - 2));
  // Whole rows of particles to a row of posts, and no more columns than there are hooks
  const turn = Math.min(Math.ceil(pitch / even), Math.floor((pitch * (ACROSS - 1)) / (reach * 2)));
  const spacing = pitch / turn;
  const across = Math.round((reach * 2) / spacing) + 1;
  const roll = turn + SPARE;
  const down = Math.min(roll + Math.ceil(hanging / spacing), Math.floor(CAPACITY / across));
  return {
    size: d.vec2u(across, down),
    turn,
    columns,
    spacing,
    slot,
    rolled: roll * spacing,
    pitch,
    post,
    gap,
    half,
    reach: ((across - 1) * spacing) / 2,
  };
}
