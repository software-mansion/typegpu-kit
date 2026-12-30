// The page's things on springs: they hop where a foot lands, and give way to a skirt going by

/** A spring's stiffness and drag, for a hop that is over in a quarter of a second. */
const [STIFF, DRAG] = [620, 24];
/** Points from a landing to where it is no longer felt, and the speed it sends the nearest off at. */
const [FELT, HOP] = [270, 210];
/** Points from the wearer to where words give way, and how readily they do. */
const [NEAR, GIVE] = [110, 11];

/** What moves together: left and top, then width and height, in points. */
export type Box = readonly [x: number, y: number, w: number, h: number];

export function createJolt(count: number) {
  const boxes: (Box | undefined)[] = Array.from({ length: count });
  const by = new Float32Array(count * 2);
  const speed = new Float32Array(count * 2);
  let moving = false;

  const each = (x: number, y: number, reach: number, push: (i: number, near: number) => void) => {
    boxes.forEach((box, i) => {
      if (!box) return;
      const [left, top, w, h] = box;
      const dx = Math.max(left - x, 0, x - left - w);
      const dy = Math.max(top - y, 0, y - top - h);
      const near = 1 - Math.hypot(dx, dy) / reach;
      if (near > 0) push(i, near);
    });
  };

  return {
    /** How far item `i` is from its place, in points. */
    x: (i: number) => by[i * 2]!,
    y: (i: number) => by[i * 2 + 1]!,

    /** Item `i` is in `box`, or nowhere. */
    place(i: number, box?: Box) {
      boxes[i] = box;
    },
    /** A foot lands at `x`, `y`. */
    land(x: number, y: number) {
      each(x, y, FELT, (i, near) => {
        speed[i * 2 + 1]! -= HOP * near;
        moving = true;
      });
    },
    /** The wearer goes by `x`, `y` at `vx` points a second, for `dt` seconds. */
    pass(x: number, y: number, vx: number, dt: number) {
      each(x, y, NEAR, (i, near) => {
        speed[i * 2]! += vx * GIVE * near * dt;
        moving = true;
      });
    },
    /** Moves on by `dt` seconds. Returns whether anything moved. */
    move(dt: number) {
      if (!moving) return false;
      const steps = Math.ceil(dt / 0.01);
      const step = dt / steps;
      let most = 0;
      for (let i = 0; i < by.length; i++) {
        for (let k = 0; k < steps; k++) {
          speed[i]! += (-STIFF * by[i]! - DRAG * speed[i]!) * step;
          by[i]! += speed[i]! * step;
        }
        most = Math.max(most, Math.abs(by[i]!), Math.abs(speed[i]!) / 20);
      }
      if (most < 0.05) {
        by.fill(0);
        speed.fill(0);
        moving = false;
      }
      return true;
    },
  };
}
