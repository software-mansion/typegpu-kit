import {
  after,
  apply,
  carry,
  cellOf,
  inverse,
  origin,
  step,
  STEPS,
  STILL,
  turn,
  wayOut,
  type Address,
  type Move,
  type Point,
} from './plane.ts';

/** A page somewhere in the plane: how to reach it from the page in the middle, and its address. */
export interface Place {
  readonly fromMiddle: Move;
  readonly address: Address;
}

/** Steps a search walks at most, far past what a pixel at the rim needs. */
const FAR = 64;

/** Where the reader is. The view stays small: the page in the middle carries the exact address. */
export function createTravel() {
  let view: Move = STILL;
  let middle = origin();
  const marks = new Map<string, Place>();

  const middlePage = () => {
    for (let i = 0; i < FAR; i++) {
      const way = wayOut(apply(inverse(view), [0, 0]));
      if (way < 0) return;
      const hop = STEPS[way]!;
      view = after(view, hop);
      middle = step(middle, way);
      for (const [name, { fromMiddle, address }] of marks)
        marks.set(name, { fromMiddle: after(inverse(hop), fromMiddle), address });
    }
  };

  const travel = {
    get view() {
      return view;
    },
    get middle() {
      return middle;
    },
    /** Moves everything by an isometry of the disk. */
    move(by: Move) {
      view = after(by, view);
      middlePage();
    },
    /** Moves everything so that what was at `from` comes a `share` of the way to `to`. */
    pull: (from: Point, to: Point, share = 1) => travel.move(carry(from, to, share)),
    /** Turns the page in the middle upright, about the point under the finger. */
    straighten(about: Point, share: number) {
      const [ax, ay] = view;
      let angle = 2 * Math.atan2(ay, ax);
      if (angle > Math.PI) angle -= 2 * Math.PI;
      if (angle < -Math.PI) angle += 2 * Math.PI;
      const home = carry([0, 0], about);
      travel.move(after(home, after(turn(-angle * share), inverse(home))));
    },
    /** The page at a point of the disk. */
    pageAt(point: Point): Place & { readonly local: Point } {
      let local = apply(inverse(view), point);
      let fromMiddle = STILL;
      let address = middle;
      for (let i = 0; i < FAR; i++) {
        const way = wayOut(local);
        if (way < 0) break;
        fromMiddle = after(fromMiddle, STEPS[way]!);
        address = step(address, way);
        local = apply(inverse(STEPS[way]!), local);
      }
      return { fromMiddle, address, local };
    },
    /** Follows a page by name from now on. */
    mark: (name: string, place: Place) => void marks.set(name, place),
    forget: (name: string) => void marks.delete(name),
    marked: (name: string) => marks.get(name),
    /** Where a place's middle is in the disk now. */
    at: ({ fromMiddle }: Place): Point => apply(after(view, fromMiddle), [0, 0]),
    /** Where a followed page's middle is in the disk now. */
    where: (name: string): Point => {
      const place = marks.get(name);
      return place ? travel.at(place) : [0, 0];
    },
  };
  return travel;
}
/** The pages that share an edge with `place`: right, left, top and bottom. */
export const neighbours = ({ fromMiddle, address }: Place): Place[] =>
  STEPS.map((hop, way) => ({ fromMiddle: after(fromMiddle, hop), address: step(address, way) }));

export type Travel = ReturnType<typeof createTravel>;

export const same = (a: Place | undefined, b: Place | undefined) =>
  !!a && !!b && a.address[6] === b.address[6] && a.address[7] === b.address[7];

export const cell = (place: Place) => cellOf(place.address);
