// Cloth against itself: each point keeps to its side of the patch of cloth round any other near it

import { grid } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import { byPoint, cloth, motion, POINT_BITS, Rest } from './weave.ts';

/** Metres kept between two layers of cloth, and the radius of the patch a point stands for. */
const LAYER = 0.009;
const PATCH = 0.014;

/** Creates the grid that finds which layers lie close, and the kernel that parts them. */
export function createLayers(root: TgpuRoot) {
  // Sorts whichever garment is bound, just before that garment's steps
  const cells = grid.create(
    root,
    {
      capacity: 2 ** POINT_BITS,
      alive: (i) => {
        'use gpu';
        return i < std.arrayLength(cloth.$.points);
      },
    },
    {
      low: d.vec3f(-1.3, -0.02, -1.2),
      size: d.vec3f(3.2, 2.2, 3.2),
      sight: 0.025,
      item: d.u32,
      position: (i) => {
        'use gpu';
        return d.vec3f(cloth.$.points[i].xyz);
      },
      itemOf: (i) => {
        'use gpu';
        return i;
      },
    },
  );
  const parting = root.createComputePipeline({
    compute: byPoint(({ gid }) => {
      'use gpu';
      const i = gid.x;
      if (i >= std.arrayLength(cloth.$.points)) return;
      const at = d.vec3f(cloth.$.points[i].xyz);
      const rest = Rest(cloth.$.rest[i]);
      const normal = d.vec3f(motion.$.normals[i].xyz);
      // Gathers lie closer together than plain cloth does
      const left = cloth.$.rest[rest.around.x].worn.xyz;
      const right = cloth.$.rest[rest.around.y].worn.xyz;
      const layer = std.min(LAYER, std.distance(left, right) * 0.45);
      let push = d.vec3f();
      let pushed = d.f32(0);
      const near = d.ref(cells.around(at));
      while (cells.next(near)) {
        const other = cells.neighbour(near);
        const beside = d.vec3f(cloth.$.points[other].xyz);
        const away = at - beside;
        if (other === i || std.dot(away, away) > PATCH * PATCH + LAYER * LAYER) continue;
        const out = motion.$.normals[other].xyz;
        const over = std.dot(away, out);
        if (std.abs(over) >= layer || std.length(away - out * over) > PATCH) continue;
        const beneath = cloth.$.rest[other].under;
        let side = std.sign(over);
        if (beneath !== rest.under) {
          // Two pieces worn together keep their order, whichever side they are found on
          side = beneath - rest.under;
        } else {
          // Its own neighbours on the cutting table are no other layer, unless folded on to it
          const sewn = std.distance(rest.worn.xyz, cloth.$.rest[other].worn.xyz) < 0.02;
          if (sewn && std.dot(out, normal) > 0) continue;
          if (std.any(std.eq(rest.around, d.vec4u(other)))) continue;
          // Lying in one plane and facing one way, it is the same sheet drawn together
          if (std.dot(out, normal) > 0.4 && std.abs(over) < layer * 0.4) continue;
        }
        push += out * (side * layer - over);
        pushed += 1;
      }
      // Moved by the next pass, as its neighbours read where it is now
      if (pushed > 0) motion.$.speeds[i] = d.vec4f(push * (0.5 / pushed), 0);
    }),
  });

  return {
    /** Finds each point's neighbours anew. */
    sort: cells.sort,
    /** Works out how far each point is to be pushed, for the next pass to move it. */
    parting,
  };
}
