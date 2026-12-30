// The solids the pictures are built from, each a grid of vertices with uv that its dots stick to

/**
 * Floats per vertex: position, u, normal, v, and along which of the form's axes, 0 to 2, u and v
 * run, so that a stretched form spreads its dots evenly.
 */
export const STRIDE = 12;

type Point = [number, number, number];
type Surface = (u: number, v: number) => Point;

export interface Form {
  readonly first: number;
  readonly count: number;
}

const cross = (a: Point, b: Point): Point => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const minus = (a: Point, b: Point): Point => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const unit = (a: Point): Point => {
  const length = Math.hypot(...a) || 1;
  return [a[0] / length, a[1] / length, a[2] / length];
};

function createMesh() {
  const vertices: number[] = [];
  const indices: number[] = [];

  /** Adds a patch over u and v from 0 to 1, facing where u × v points. */
  const patch = (
    across: number,
    along: number,
    at: Surface,
    options: {
      /** Lengths along the patch, in units of the form. */
      uv: (u: number, v: number) => [number, number];
      /** The axes they run along. Default x and y. */
      axes?: [number, number];
      normal?: (p: Point) => Point;
    },
  ) => {
    const { uv, axes = [0, 1], normal } = options;
    const base = vertices.length / STRIDE;
    const e = 1e-3;
    for (let j = 0; j <= along; j++) {
      for (let i = 0; i <= across; i++) {
        const u = i / across;
        const v = j / along;
        const p = at(u, v);
        // Slopes from inside the patch, where a pole has none
        const cu = Math.min(Math.max(u, e), 1 - e);
        const cv = Math.min(Math.max(v, 4 * e), 1 - 4 * e);
        const n = normal
          ? normal(p)
          : unit(
              cross(
                minus(at(cu + e, cv), at(cu - e, cv)),
                minus(at(cu, cv + e), at(cu, cv - e)),
              ),
            );
        const [across_, along_] = uv(u, v);
        vertices.push(...p, across_, ...n, along_, ...axes, 0, 0);
      }
    }
    for (let j = 0; j < along; j++) {
      for (let i = 0; i < across; i++) {
        const a = base + j * (across + 1) + i;
        const b = a + across + 1;
        indices.push(a, a + 1, b + 1, a, b + 1, b);
      }
    }
  };

  /** Adds a form: everything `build` draws. */
  const form = (build: () => void): Form => {
    const first = indices.length;
    build();
    return { first, count: indices.length - first };
  };

  return { vertices, indices, patch, form };
}

/** A profile's radius and height from 0 to 1 along it, turned about y. */
type Profile = (v: number) => readonly [radius: number, height: number];

/** Runs through points at even steps, smoothly. */
const through =
  (points: readonly (readonly [number, number])[]): Profile =>
  (v) => {
    const at = Math.min(Math.max(v, 0), 1) * (points.length - 1);
    const i = Math.min(Math.floor(at), points.length - 2);
    const f = at - i;
    const p = (k: number, axis: 0 | 1) =>
      points[Math.min(Math.max(k, 0), points.length - 1)]![axis];
    const blend = (axis: 0 | 1) => {
      const [a, b, c, e] = [p(i - 1, axis), p(i, axis), p(i + 1, axis), p(i + 2, axis)];
      return (
        b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - e + f * (3 * (b - c) + e - a)))
      );
    };
    return [Math.max(blend(0), 0), blend(1)];
  };

export function createForms() {
  const mesh = createMesh();
  const { patch, form } = mesh;

  const lathe = (profile: Profile, around: number, along: number) => {
    // How far along the profile each v is
    const run = [0];
    for (let k = 1; k <= 64; k++) {
      const [r, y] = profile(k / 64);
      const [r0, y0] = profile((k - 1) / 64);
      run.push(run[k - 1]! + Math.hypot(r - r0, y - y0));
    }
    const lengthAt = (v: number) => {
      const k = Math.min(Math.floor(v * 64), 63);
      return run[k]! + (run[k + 1]! - run[k]!) * (v * 64 - k);
    };
    patch(
      around,
      along,
      (u, v) => {
        const [r, y] = profile(v);
        const a = -u * Math.PI * 2;
        return [Math.cos(a) * r, y, Math.sin(a) * r];
      },
      { uv: (u, v) => [u * Math.PI * 2, lengthAt(v)] },
    );
  };

  /** A box with corners rounded by `round` of its half size, as six bulged faces. */
  const block = (round: number, cells: number) => {
    for (let axis = 0; axis < 3; axis++) {
      for (const side of [-1, 1]) {
        const at = (u: number, v: number): Point => {
          const a = (u * 2 - 1) * side;
          const b = v * 2 - 1;
          const p: Point = [0, 0, 0];
          p[axis] = side;
          p[(axis + 1) % 3] = a;
          p[(axis + 2) % 3] = b;
          const core = p.map((c) => Math.min(Math.max(c, -1 + round), 1 - round)) as Point;
          const n = unit(minus(p, core));
          return [core[0] + n[0] * round, core[1] + n[1] * round, core[2] + n[2] * round];
        };
        patch(cells, cells, at, {
          normal: (p) =>
            unit(
              minus(p, p.map((c) => Math.min(Math.max(c, -1 + round), 1 - round)) as Point),
            ),
          uv: (u, v) => [u * 2, v * 2],
          axes: [(axis + 1) % 3, (axis + 2) % 3],
        });
      }
    }
  };

  const forms = {
    /** A ball of radius 1. */
    ball: form(() => block(1, 9)),
    /** A round bar of radius 1 from y 0 to 1, open at its ends, which balls close. */
    rod: form(() => lathe((v) => [1, v], 16, 1)),
    /** A can of radius 1 from y 0 to 1. */
    can: form(() =>
      lathe(
        through([
          [0, 0],
          [0.92, 0],
          [1, 0.03],
          [1, 0.5],
          [1, 0.97],
          [0.92, 1],
          [0, 1],
        ]),
        28,
        18,
      ),
    ),
    /** A cone of radius 1 at y 0 with a blunt tip at 1. */
    cone: form(() =>
      lathe(
        through([
          [0, 0],
          [1, 0],
          [0.62, 0.45],
          [0.2, 0.93],
          [0, 1],
        ]),
        18,
        12,
      ),
    ),
    /** A box from -1 to 1 with rounded edges. */
    block: form(() => block(0.18, 6)),
    /** A softer box. */
    pillow: form(() => block(0.55, 7)),
    /** A ring of radius 1 about z, a fifth as thick. */
    ring: form(() =>
      patch(
        28,
        10,
        (u, v) => {
          const a = u * Math.PI * 2;
          const b = v * Math.PI * 2;
          const r = 1 + 0.2 * Math.cos(b);
          return [Math.cos(a) * r, Math.sin(a) * r, 0.2 * Math.sin(b)];
        },
        { uv: (u, v) => [u * 6.28, v * 1.26], axes: [0, 0] },
      ),
    ),
    /** A flower pot, 1 at its rim and from y 0 to 1.2, with earth in it. */
    pot: form(() =>
      lathe(
        through([
          [0, 0],
          [0.68, 0],
          [0.76, 0.28],
          [0.84, 0.56],
          [0.9, 0.84],
          [1.04, 0.86],
          [1.05, 1.0],
          [1.04, 1.18],
          [0.9, 1.18],
          [0.86, 1.06],
          [0, 1.04],
        ]),
        30,
        40,
      ),
    ),
    /** A mug of radius 1 from y 0 to 1.7, filled nearly to the brim. */
    mug: form(() =>
      lathe(
        through([
          [0, 0],
          [0.72, 0],
          [0.92, 0.12],
          [1, 0.45],
          [1, 0.85],
          [1, 1.25],
          [1, 1.66],
          [0.95, 1.7],
          [0.88, 1.66],
          [0.87, 1.5],
          [0, 1.49],
        ]),
        36,
        40,
      ),
    ),
    /** A saucer of radius 1. */
    saucer: form(() =>
      lathe(
        through([
          [0, 0],
          [0.5, 0],
          [0.62, 0.03],
          [0.85, 0.12],
          [1, 0.2],
          [1, 0.24],
          [0.84, 0.18],
          [0.6, 0.09],
          [0, 0.08],
        ]),
        36,
        24,
      ),
    ),
    /**
     * A leaf from the origin to y 1, 0.42 to each side, folded along its middle and arching back
     * toward -z.
     */
    leaf: form(() => {
      const at =
        (side: number): Surface =>
        (u, v) => {
          const x = (u * 2 - 1) * side;
          const wide = 0.42 * Math.sin(Math.PI * Math.min(v, 1) ** 0.72) ** 0.8;
          const thick = 0.02 * Math.sin(Math.PI * v) * (1 - x * x);
          return [
            x * wide,
            v - 0.12 * v * v,
            Math.abs(x) * wide * 0.4 - v * v * 0.42 + thick * side,
          ];
        };
      const uv = (u: number, v: number): [number, number] => [u * 0.84, v];
      patch(8, 12, at(1), { uv });
      patch(8, 12, at(-1), { uv });
    }),
    /** A drop of radius 1, its tip at y 2.2. */
    drop: form(() =>
      lathe(
        through([
          [0, -1],
          [0.7, -0.75],
          [1, 0],
          [0.7, 0.8],
          [0.25, 1.6],
          [0, 2.2],
        ]),
        18,
        16,
      ),
    ),
    /**
     * The stage: a floor from z 0 to -1 at y 0 that curves up into a wall as high as 1, from
     * x -1 to 1.
     */
    stage: form(() =>
      patch(
        24,
        40,
        (u, v) => {
          const x = u * 2 - 1;
          const round = 0.16;
          const floor = 1 - round;
          const bend = (round * Math.PI) / 2;
          const s = v * (2 * floor + bend);
          if (s < floor) return [x, 0, -s];
          if (s < floor + bend) {
            const a = (s - floor) / round;
            return [x, round * (1 - Math.cos(a)), -floor - round * Math.sin(a)];
          }
          return [x, round + s - floor - bend, -1];
        },
        { uv: (u, v) => [u * 3, v * 3] },
      ),
    ),
    /** A sheet from -1 to 1 in x and y, facing +z. */
    card: form(() => patch(10, 10, (u, v) => [u * 2 - 1, v * 2 - 1, 0], { uv: (u, v) => [u * 2, v * 2] })),
  };

  return {
    forms,
    vertices: new Float32Array(mesh.vertices),
    indices: new Uint32Array(mesh.indices),
  };
}

export type FormName = keyof ReturnType<typeof createForms>['forms'];
