// The tiles you choose from, as cards that float over the heap you raised. They come off the deck in
// its middle one after another and turn over on the way, each turned as its tile would lie on the
// land. The one you take flies back to its place, and the others go back into the deck

import { cameras, clock, meshPool, type CameraBase, type passes } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { KINDS, HEAP_REACH, type Offer } from './hand.ts';
import { BORDER, dusk, faceOf, INK, KIND, kindOf, RIM, UNDERSIDE } from './palette.ts';
import { ago, around, drawnFrom, THIN, turned, type Pool } from './piece.ts';
import { GROUND, VARIANTS } from './rules.ts';
import type { TileName } from './tiles.ts';

/** How wide the place of a card is, at most and before they take two rows, in halves of the view. */
const WIDEST = 0.23;
const NARROWEST = 0.15;
/** The share of the view's width they may take, and how far they keep from its edges. */
const SPREAD = 0.94;
const KEEP_OFF = 0.07;
/** How high the place of a card is, as a share of its width, and how much of it the card fills. */
const LEAN = 0.86;
const FILLS = 0.8;
/** How much lower the ends of a single row lie than its middle, in places: at least, and at most. */
const BENDS = { least: 0.4, most: 1.9 };
/** How far the cards keep from the heap. */
const CLEAR = 0.03;
/** How steeply you look down on a card, at least, in radians. */
const FACING = 1.05;
/** How far beside the heap and its cards the pointer is still with them, in halves of the view. */
const STRAYS = 0.16;

/** Seconds until the first card comes, between one and the next, and that each flies. */
const DEALS = { waits: 0.1, next: 0.035, takes: 0.36 };
/** Seconds the cards take back to the deck, and the one you took to its place. */
const RETURNS = 0.2;
const LANDS = 0.34;
/** Seconds a card takes to turn over to its next way, and between one and the next. */
const FLIPS = { takes: 0.34, next: 0.03 };
/** How fast a card goes to its place, and grows under the pointer, a second. */
const SHIFTS = 16;
const HOVER_RATE = 18;
/** How much larger the card under the pointer is. */
const LARGER = 0.26;
/** How far from the eye they lie, clear of any ground. */
const NEAR = 0.64;
/** Where the light on the cards comes from, whichever way the sun stands. */
const CARD_LIGHT = std.normalize(d.vec3f(-0.5, 1, 0.45));

/** Where the deck in the middle of a heap stands in the view, in halves of its height. */
export interface Deck {
  readonly x: number;
  readonly top: number;
  readonly foot: number;
  /** How far up and down the view the heap reaches. */
  readonly back: number;
  readonly front: number;
  /** How wide a tile is there, and how far it is from the eye. */
  readonly tile: number;
  readonly far: number;
}

export interface Place {
  readonly x: number;
  readonly y: number;
  readonly wide: number;
}

/** The places of `count` cards in an arc over a heap or, with no room there, under it. */
export function placesOf(count: number, aspect: number, deck: Deck): Place[] {
  const room = aspect * 2 * SPREAD;
  const rows = room / count < NARROWEST ? 2 : 1;
  const per = Math.ceil(count / rows);
  const wide = Math.min(WIDEST, room / per);
  const high = rows * wide * LEAN;

  const aside = (room - per * wide) / 2;
  const x = Math.min(Math.max(deck.x, -aside), aside);
  const most = 1 - KEEP_OFF;
  const above = Math.max(deck.back, deck.top) + CLEAR;
  const below = Math.min(deck.front, deck.foot) - CLEAR;
  const under = above + high > most && below - high > -most;
  const top = under ? below : Math.min(above + high, most);
  // The ends come down beside the heap
  const falls = (under ? deck.foot - below : above - deck.top) / wide;
  const bend =
    rows === 1 && per > 2 ? wide * Math.min(Math.max(falls, BENDS.least), BENDS.most) : 0;

  return Array.from({ length: count }, (_, nth) => {
    const row = Math.floor(nth / per);
    const here = Math.min(per, count - row * per);
    const along = nth - row * per - (here - 1) / 2;
    const drops = bend * (along / Math.max((per - 1) / 2, 1)) ** 2;
    const down = (row + 0.5) * wide * LEAN + (under ? -drops : drops);
    return { x: x + along * wide, y: top - down, wide };
  });
}

const Card = d.struct({
  /** Where it is, in halves of the view's height, how wide its tile is there, and how far away. */
  at: d.vec4f,
  before: d.vec4f,
  /** How far it has turned over and towards you, in radians, now and a frame ago. */
  angle: d.vec2f,
  yaw: d.f32,
  /** How much the pointer is on it, from 0 to 1. */
  over: d.f32,
});

const Corner = d.struct({
  position: d.vec4f,
  normal: d.vec3f,
  paint: d.u32,
  /** Where on its tile it is. */
  share: d.vec2f,
  over: d.f32,
});
const Seen = d.struct({ color: d.vec4f });

const dot = (a: readonly number[], b: readonly number[]) =>
  a.reduce((sum, value, axis) => sum + value * b[axis], 0);

/** Where a point of the view, from 0 to 1 from its top left, is in halves of its height. */
const pointOf = (x: number, y: number, aspect: number) => [(x * 2 - 1) * aspect, 1 - y * 2];

/** Where a deck on the ground at `foot` stands in a view, in the middle of its heap. */
function deckIn(
  view: cameras.CpuView,
  aspect: number,
  { foot, high }: Pick<Dealt, 'foot' | 'high'>,
): Deck | undefined {
  const middle = { origin: [0, 0, 0], direction: [0, 0, 0] };
  const edge = { origin: [0, 0, 0], direction: [0, 0, 0] };
  view.ray(0, 0, middle);
  view.ray(0, 1, edge);
  const top = [foot[0], foot[1] + high, foot[2]];
  const low = [0, 0, 0];
  const tip = [0, 0, 0];
  if (!view.project(foot, low) || !view.project(top, tip)) return undefined;
  const way = top.map((value, axis) => value - middle.origin[axis]);
  const far = dot(way, middle.direction);
  // The lens, from the angle between the middle of the view and its top
  const cos = dot(middle.direction, edge.direction);
  const tile = cos / Math.sqrt(1 - cos * cos) / far;
  const [dx, , dz] = middle.direction;
  const ahead = (HEAP_REACH + 0.5) / Math.max(Math.hypot(dx, dz), 1e-3);
  const heightAt = (along: number) => {
    const at = [0, 0, 0];
    const point = [foot[0] + dx * along, foot[1] + high / 2, foot[2] + dz * along];
    return view.project(point, at) ? at[1] : low[1];
  };
  return {
    x: tip[0] * aspect,
    top: tip[1],
    foot: low[1],
    back: heightAt(ahead),
    front: heightAt(-ahead),
    tile,
    far,
  };
}

/** What the cards are dealt from: the ground under a deck, its height and a tile of each kind. */
export interface Dealt {
  readonly foot: readonly number[];
  readonly high: number;
  readonly offers: readonly Offer[];
}

/** What a frame of the cards needs. */
export interface Step {
  readonly now: number;
  readonly dt: number;
  readonly aspect: number;
  /** The variant under the pointer. */
  readonly over: number | undefined;
  /** The variant you took last. */
  readonly took: number | undefined;
}

export interface CardsOptions {
  readonly camera: CameraBase & cameras.CpuView;
  readonly pool: Pool;
  /** The mesh of a tile in the pool. */
  readonly meshOf: (tile: TileName) => meshPool.Mesh;
}

export function createCards(root: TgpuRoot, { camera, pool, meshOf }: CardsOptions) {
  const meshes = KINDS.map(({ tile }) => meshOf(tile));
  const buffer = root.createBuffer(d.arrayOf(Card, KINDS.length)).$usage('storage').$name('cards');
  const cards = buffer.as('readonly');

  const states = KINDS.map(() => ({
    shows: 0,
    place: { x: 0, y: 0, wide: 0 },
    at: [0, 0, 0, 1],
    dealt: 0,
    angle: 0,
    /** How far it has turned over to its next way, from 0 to 1. */
    turn: 1,
    over: 0,
    took: false,
  }));
  /** The deck the cards are from. */
  let from: Pick<Dealt, 'foot' | 'high'> | undefined;
  let since = 0;
  let turnedAt = 0;
  let ways = '';
  /** How far the cards lean towards you once they are dealt, now and a frame ago. */
  let leans = 0;
  let leant = 0;
  const middle = { origin: [0, 0, 0], direction: [0, 0, 0] };
  /** Where the deck and the cards to choose from are in the view, or undefined with none. */
  let laid: { deck: Deck; offers: readonly Offer[]; places: Place[]; aspect: number } | undefined;

  const drawing: passes.Drawing<typeof Corner, d.Infer<typeof Seen>> = {
    ...drawnFrom(pool),
    label: 'cards',
    Vertex: Corner,
    at: (vertexIndex, instanceIndex) => {
      'use gpu';
      const card = cards.$[instanceIndex];
      const vertex = meshPool.vertexAt(vertexIndex);
      const view = cameras.current.$;
      const forward = cameras.forwardOf(view);
      const lens = cameras.lensOf(view);
      const at = std.mix(card.at, card.before, ago.$);
      const local = turned(vertex.position, card.yaw);
      const angle = std.mix(card.angle.x, card.angle.y, ago.$);
      const point = around(
        d.vec3f(local.x, std.max(local.y, THIN) - GROUND, local.z),
        view.right,
        angle,
      );
      // Every card looks as if it lay in the middle of the view
      const x = at.x + std.dot(point, view.right) * at.z;
      const y = at.y + std.dot(point, view.up) * at.z;
      const away = at.w + (std.dot(point, forward) * at.z * at.w) / lens.y;
      const behind = cameras.toClip(view.position + forward * away);
      return Corner({
        position: d.vec4f((x * lens.x) / lens.y, y, behind.z / behind.w, 1) * at.w,
        normal: around(turned(vertex.normal, card.yaw), view.right, angle),
        paint: std.select(pool.extra.paint(vertexIndex), UNDERSIDE, vertex.normal.y < -0.5),
        share: vertex.position.xz + 0.5,
        over: card.over,
      });
    },
    pixelOf: (corner) => {
      'use gpu';
      const kind = kindOf(corner.paint);
      const face = faceOf(kind, corner.share, INK.$[KIND.ground] * 0.8);
      // The cards you choose from print darker than the heap, to stand out from it
      const color = face.xyz * std.select(d.f32(1), 0.45, kind === KIND.road);
      const light = 0.62 + 0.5 * std.saturate(std.dot(std.normalize(corner.normal), CARD_LIGHT));
      const rim = std.smoothstep(BORDER, BORDER * 0.7, face.w) * corner.over;
      return Seen({ color: d.vec4f(std.mix(color * light * (1 - dusk.$ * 0.35), RIM, rim), 1) });
    },
    draw(pass) {
      meshes.forEach(({ indexCount, firstIndex, baseVertex }, kind) => {
        if (states[kind].dealt > 0) pass.drawIndexed(indexCount, 1, firstIndex, baseVertex, kind);
      });
    },
  };

  return {
    drawing,

    /**
     * What lies at a point of the view: the variant of a card, or `between` two of them, the `deck`,
     * or only the land, `near` the heap or `far` from it. Undefined without cards.
     */
    at(x: number, y: number): number | 'between' | 'deck' | 'near' | 'far' | undefined {
      if (!laid) return undefined;
      const { deck, offers, places, aspect } = laid;
      const [px, py] = pointOf(x, y, aspect);
      let close = Infinity;
      for (const [nth, place] of places.entries()) {
        const aside = Math.abs(px - place.x) / place.wide;
        const over = Math.abs(py - place.y) / place.wide;
        if (aside <= 0.5 && over <= LEAN / 2) return offers[nth].variant;
        close = Math.min(close, Math.max(aside, over));
      }
      if (close < 0.75) return 'between';
      const half = Math.max(deck.tile * 0.6, 0.03);
      const aside = Math.abs(px - deck.x);
      if (aside < half && py < deck.top + half && py > deck.foot - half) return 'deck';
      const heap = Math.hypot(px - deck.x, py - deck.foot) - deck.tile * (HEAP_REACH + 1);
      const cardsAway = Math.min(
        ...places.map((place) => Math.hypot(px - place.x, py - place.y) - place.wide / 2),
      );
      return Math.min(heap, cardsAway) < STRAYS ? 'near' : 'far';
    },

    /** Moves the cards on by a frame. They are `dealt` from a deck, or go back to it without. */
    step(dealt: Dealt | undefined, { now, dt, aspect, over, took }: Step) {
      if (dealt && (dealt.foot[0] !== from?.foot[0] || dealt.foot[2] !== from.foot[2])) {
        since = now;
        for (const card of states) card.dealt = 0;
      }
      from = dealt ?? from;
      laid = undefined;
      if (!from || (!dealt && states.every((card) => card.dealt <= 0))) return;
      const deck = deckIn(camera, aspect, from);
      if (!deck) return;
      const offers = dealt?.offers ?? [];
      const places = placesOf(offers.length, aspect, deck);
      if (dealt && offers.length > 0) laid = { deck, offers, places, aspect };
      // Flat on the deck, then towards you
      camera.ray(0, 0, middle);
      leant = leans;
      leans = Math.max(FACING + Math.asin(middle.direction[1]), 0);
      const asked = offers.map(({ variant }) => variant).join();
      if (asked !== ways) turnedAt = now;
      ways = asked;

      const rows = states.map((card, kind) => {
        const before = { at: card.at, dealt: card.dealt, angle: card.angle };
        const nth = offers.findIndex((offer) => offer.kind === kind);
        const offer = nth < 0 ? undefined : offers[nth];
        if (offer && now - since > DEALS.waits + nth * DEALS.next) {
          const place = places[nth];
          if (card.dealt <= 0) {
            Object.assign(card, { place, shows: offer.variant, turn: 1, took: false });
          }
          const share = clock.ease(dt, SHIFTS);
          card.place = {
            x: std.mix(card.place.x, place.x, share),
            y: std.mix(card.place.y, place.y, share),
            wide: std.mix(card.place.wide, place.wide, share),
          };
          card.dealt = Math.min(card.dealt + dt / DEALS.takes, 1);
          const turns = now - turnedAt > nth * FLIPS.next;
          if (card.turn >= 1 && card.shows !== offer.variant && turns) card.turn = 0;
          const turn = card.turn;
          card.turn = Math.min(turn + dt / FLIPS.takes, 1);
          if (turn < 0.5 && card.turn >= 0.5) card.shows = offer.variant;
        } else {
          const { first, count } = KINDS[kind];
          if (took !== undefined && took >= first && took < first + count && card.dealt > 0) {
            Object.assign(card, { took: true, shows: took, turn: 1 });
          }
          card.dealt = Math.max(card.dealt - dt / (card.took ? LANDS : RETURNS), 0);
        }
        const points = over !== undefined && offer?.variant === over ? 1 : 0;
        card.over = std.mix(card.over, points, clock.ease(dt, HOVER_RATE));

        // It is over the land at once, and grows and slows down on its way
        const yaw = VARIANTS[card.shows].turn * (Math.PI / 2);
        const t = 1 - (1 - card.dealt) ** 3;
        card.at = [
          std.mix(deck.x, card.place.x, t),
          std.mix(deck.top, card.place.y, t) +
            Math.sin(card.dealt * Math.PI) * 0.1 * (1 - card.dealt),
          deck.tile * ((card.place.wide * FILLS * (1 + card.over * LARGER)) / deck.tile) ** t,
          std.mix(deck.far, NEAR * (1 - card.over * 0.1), Math.min(card.dealt * 6, 1)),
        ];
        const eased = std.smoothstep(0, 1, card.turn);
        const back = card.took ? 0 : (1 - std.smoothstep(0.1, 0.9, card.dealt)) * Math.PI;
        card.angle = (card.turn < 0.5 ? eased : eased - 1) * Math.PI - back;
        const flips = Math.abs(card.angle - before.angle) > Math.PI / 2;
        const [x, y, wide, far] = card.at;
        const last = before.dealt > 0 ? before.at : card.at;
        return {
          at: d.vec4f(x, y, wide, far),
          before: d.vec4f(last[0], last[1], last[2], last[3]),
          angle: d.vec2f(
            card.angle + leans * card.dealt,
            flips ? card.angle + leans * card.dealt : before.angle + leant * before.dealt,
          ),
          yaw,
          over: card.over,
        };
      });
      buffer.write(rows);
    },

    reset() {
      from = undefined;
      laid = undefined;
      for (const card of states) card.dealt = 0;
    },

    destroy: () => buffer.destroy(),
  };
}
