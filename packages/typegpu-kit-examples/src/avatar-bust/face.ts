// The human face the cast shares, modelled once with the proportions each member gives it

import { d, tgpu } from 'typegpu';
import { carve, egg, limb, press } from './clay.ts';

/** Where a head's eyes sit, and how large they are. Heads are mirrored, so x is above 0. */
export interface Eye {
  readonly at: d.v3f;
  readonly radius: number;
}

export interface Features {
  readonly eye: Eye;
  /** Half the skull's width, and the jaw's at its corners. */
  readonly skull: number;
  readonly jaw: number;
  /** How far down the chin comes, how far out, and its radius. */
  readonly chin: { readonly low: number; readonly out: number; readonly size: number };
  /** Cheekbones' and cheeks' fullness. */
  readonly bones: number;
  readonly cheeks: number;
  /** How far the brow stands out over the eye, and how far its outer end drops. */
  readonly brow: number;
  readonly droop: number;
  /** The nose's bridge and tip widths, how far its tip comes out and its height. */
  readonly nose: {
    /** Where the bridge starts, up from the eyes' middle. Default the brow. */
    readonly root?: number;
    readonly bridge: number;
    readonly tip: number;
    readonly out: number;
    readonly low: number;
  };
  /** Half the mouth's width, its height, and how full its lips are. */
  readonly mouth: {
    readonly wide: number;
    readonly y: number;
    readonly full: number;
    /** How far the corners droop, below 0 for a smile. */
    readonly sour: number;
  };
}

/** A face's skull, features and mouth, without ears or hair. */
export function modelFace(f: Features) {
  const { eye, chin, nose, mouth } = f;
  return (p: d.v3f) => {
    'use gpu';
    // Skull, face and jaw
    let s = egg(p, d.vec3f(0, 0.28, -0.14), d.vec3f(f.skull, 0.74, 0.84));
    s = press(s, egg(p, d.vec3f(0, -0.18, 0.14), d.vec3f(f.skull * 0.8, 0.7, 0.56)), 0.18);
    s = press(
      s,
      limb(
        p,
        d.vec3f(f.jaw, -0.46, 0.02),
        d.vec3f(0.06, chin.low + 0.1, chin.out - 0.1),
        0.13,
        chin.size,
      ),
      0.2,
    );
    s = press(
      s,
      egg(p, d.vec3f(0, chin.low, chin.out), d.vec3f(chin.size * 1.25, chin.size, chin.size)),
      0.12,
    );
    s = press(s, egg(p, d.vec3f(0.4, -0.1, 0.4), d.vec3f(0.2, 0.12, 0.2) * f.bones), 0.14);
    s = press(s, egg(p, d.vec3f(0.33, -0.34, 0.42), d.vec3f(0.24, 0.22, 0.22) * f.cheeks), 0.14);

    // Eye sockets under the brow
    s = carve(
      s,
      egg(p, eye.at + d.vec3f(0.01, 0.015, 0.2), d.vec3f(1.18, 0.98, 1) * eye.radius),
      0.1,
    );
    s = press(
      s,
      limb(
        p,
        d.vec3f(0.1, eye.at.y + eye.radius * 1.12, eye.at.z + 0.17),
        d.vec3f(
          eye.at.x + eye.radius * 1.05,
          eye.at.y + eye.radius * 1.2 - f.droop,
          eye.at.z + 0.03,
        ),
        0.055 * f.brow,
        0.045 * f.brow,
      ),
      0.08,
    );

    // Nose: a straight Greek bridge from the forehead, a ball and wings
    const top = d.vec3f(0, eye.at.y + (nose.root ?? eye.radius * 1.1), 0.68);
    const tip = d.vec3f(0, nose.low, nose.out);
    s = press(s, limb(p, top, tip, nose.bridge, nose.tip), 0.07);
    s = press(
      s,
      egg(p, tip + d.vec3f(nose.tip * 1.05, 0.0, -0.11), d.vec3f(0.62, 0.62, 0.85) * nose.tip),
      0.04,
    );
    s = carve(
      s,
      egg(
        p,
        tip + d.vec3f(nose.tip * 0.62, -nose.tip * 0.75, -0.07),
        d.vec3f(0.3, 0.42, 0.6) * nose.tip,
      ),
      0.02,
    );

    // Mouth: a mound, two lips and the line between them
    const m = d.vec3f(0, mouth.y, 0.62);
    s = press(s, egg(p, m, d.vec3f(mouth.wide * 1.35, 0.2, 0.17)), 0.12);
    s = carve(
      s,
      limb(p, d.vec3f(0, mouth.y + 0.09, 0.82), d.vec3f(0, nose.low - 0.1, 0.83), 0.022, 0.014),
      0.05,
    );
    const bend = p.x * p.x;
    const lip = p + d.vec3f(0, bend * mouth.sour, bend * 0.9);
    s = press(
      s,
      egg(
        lip,
        m + d.vec3f(0.055, 0.045, 0.145),
        d.vec3f(mouth.wide * 0.8, 0.045, 0.06) * mouth.full,
      ),
      0.03,
    );
    s = press(
      s,
      egg(lip, m + d.vec3f(0, -0.06, 0.14), d.vec3f(mouth.wide * 0.72, 0.052, 0.065) * mouth.full),
      0.03,
    );
    const line = limb(
      lip,
      m + d.vec3f(0, -0.004, 0.2),
      m + d.vec3f(mouth.wide, 0.004, 0.17),
      0.014,
      0.01,
    );
    s = carve(s, line, 0.03);
    s = carve(s, egg(p, m + d.vec3f(0, -0.16, 0.17), d.vec3f(0.12, 0.04, 0.05)), 0.07);
    return s;
  };
}

/** A human ear: a cupped shell with a rim and a lobe, leaning back. */
export const ear = tgpu.fn(
  [d.vec3f, d.vec3f, d.f32],
  d.f32,
)((p, at, size) => {
  'use gpu';
  const q = (p - at) / size;
  const l = d.vec3f(q.x - q.z * -0.35, q.y + q.z * 0.15, q.z + q.x * -0.35);
  let e = egg(l, d.vec3f(0, 0, 0), d.vec3f(0.07, 0.2, 0.13));
  e = carve(e, egg(l, d.vec3f(0.07, 0.02, 0.015), d.vec3f(0.06, 0.13, 0.07)), 0.03);
  e = press(e, egg(l, d.vec3f(0, -0.17, 0.03), d.vec3f(0.045, 0.06, 0.05)), 0.03);
  return e * size;
});
