// A cloud that hangs over the case and rains on it

import { WRAP } from './bits.ts';
import { TABLE } from './device.ts';
import { createFigure } from './figures.ts';
import type { Shapes } from './models.ts';
import { addPart, mix, smooth, standing, turn, type Bits } from './rig.ts';
import type { Vec3 } from './shapes.ts';
import { leap, onward, rim, type World } from './ways.ts';

export function createCloud(bits: Bits, shapes: Shapes) {
  const figure = createFigure(bits, shapes, 'cloud');
  let progress = 0;
  const rain = Array.from({ length: 14 }, () =>
    addPart(bits, shapes.drop, { size: [0.022, 0.13, 0.022], wrap: WRAP.round, tone: 0 }),
  );

  return {
    update({ dt, angle, out, unwinding, middle, radius, within }: World) {
      progress = onward(progress, dt, 1.6, 0.8, out > 0.4 && !unwinding);
      const c = smooth(0, 1, progress);
      const drift = 4.35 - angle * 0.02;
      const sky: Vec3 = [Math.cos(drift) * 1.5, 1.35, Math.sin(drift) * 1.25 + 0.2];
      const low: Vec3 = [
        middle[0] - radius * 0.4,
        middle[1] + radius * 1.02,
        middle[2] + radius * 0.35,
      ];
      const cloudAt = leap(low, sky, c, 0.4);
      const cloudSize = mix(radius * 0.5, 1.25, c);
      figure.draw({
        at: cloudAt,
        turned: turn(1, -0.4),
        scale: cloudSize,
        inside: c < 0.2 ? within : 0,
        pull: unwinding ? Math.sin(Math.PI * c) * 0.5 : 0,
        stride: 0,
        up: 0,
      });
      rain.forEach((drop, k) => {
        const fall = (((angle * 0.16 + k * 0.618) % 1) + 1) % 1;
        const x = cloudAt[0] + Math.cos(k * 2.4) * 0.34 * Math.sqrt((k + 1) / 14) * cloudSize;
        const z = cloudAt[2] + Math.sin(k * 2.4) * 0.2 * cloudSize;
        const inCase = Math.hypot(x, z) < rim(-Math.atan2(z, x));
        // Drops that meet the planet end on it
        const over = radius ** 2 - (x - middle[0]) ** 2 - (z - middle[2]) ** 2;
        const crown = over > 0 ? middle[1] + Math.sqrt(over) : -Infinity;
        const floor = Math.max(inCase ? 0 : TABLE, crown);
        drop.put(
          standing([x, mix(cloudAt[1] - 0.2, floor, fall), z], 1),
          [0, 0, 0],
          undefined,
          smooth(0.8, 1, c),
        );
      });
    },
  };
}
