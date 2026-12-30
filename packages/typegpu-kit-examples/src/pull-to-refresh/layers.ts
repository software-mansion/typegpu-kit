import { grid, rows } from '@typegpu/kit';
import { d, std, type TgpuComputePass, type TgpuRoot } from 'typegpu';
import type { Cloth } from './cloth.ts';
import { CAPACITY } from './layout.ts';

/** The room the page moves in, which cloth outside it leaves without touching itself. */
const ROOM = { low: d.vec3f(-3.4, -1.7, -0.44), size: d.vec3f(6.8, 2.9, 1.3) };
/** Cell of the neighbour grid, more than the cloth is thick. */
const SIGHT = 0.034;
/** Thickness of two layers, for the particles' spacing. */
const THICK = 1.15;
/** Particles along the cloth closer than this many are held apart by their links instead. */
const KIN = 4;
/** Share of an overlap closed in a pass, and of the layers' sliding that rubs away. */
const PART = 0.4;
const RUB = 0.3;

const Speck = d.struct({ at: d.vec3f, slot: d.u32, was: d.vec3f });

/** Keeps the page's folds from passing through each other, with the kit's neighbour grid. */
export function createLayers(root: TgpuRoot, cloth: Cloth) {
  const { plan, now, before } = cloth;
  const cells = grid.create(
    root,
    {
      capacity: CAPACITY,
      alive: (slot: number) => {
        'use gpu';
        const size = plan.$.size;
        if (slot >= size.x * size.y) {
          return false;
        }
        return cloth.woundAt(cloth.rowOf(std.intdiv(slot, size.x)), cloth.rig.$.fedTo) <= 0;
      },
    },
    {
      low: ROOM.low,
      size: ROOM.size,
      sight: SIGHT,
      item: Speck,
      position: (slot: number) => {
        'use gpu';
        return d.vec3f(now.$[slot].xyz);
      },
      itemOf: (slot: number) => {
        'use gpu';
        return Speck({ at: now.$[slot].xyz, slot, was: before.$[slot].xyz });
      },
    },
  );

  const part = rows.each(
    root,
    { capacity: CAPACITY, count: cells.sorted.count, dispatch: cells.sorted.dispatch },
    function part(entry) {
      'use gpu';
      const own = cells.neighbourAt(entry);
      const across = plan.$.size.x;
      const column = d.i32(own.slot % across);
      const row = d.i32(cloth.rowOf(std.intdiv(own.slot, across)));
      const thick = plan.$.spacing * THICK;

      let push = d.vec3f();
      let drift = d.vec3f();
      let touching = d.f32(0);
      const near = d.ref(cells.around(own.at));
      while (cells.next(near)) {
        const other = cells.neighbour(near);
        const off = own.at - other.at;
        const apart = std.length(off);
        if (apart < thick && apart > 1e-6) {
          const columns = std.abs(d.i32(other.slot % across) - column);
          const lines = std.abs(d.i32(cloth.rowOf(std.intdiv(other.slot, across))) - row);
          if (std.max(columns, lines) >= KIN) {
            push += off * ((thick - apart) / apart);
            drift += other.at - other.was - (own.at - own.was);
            touching += 1;
          }
        }
      }
      if (touching > 0) {
        // Both positions move, so parting two layers adds no speed
        const shift = push * (PART / touching);
        now.$[own.slot] = d.vec4f(own.at + shift, 0);
        before.$[own.slot] = d.vec4f(own.was + shift - drift * (RUB / touching), 0);
      }
    },
  );

  return {
    part(pass: TgpuComputePass) {
      cells.sort(pass);
      part.dispatch(pass);
    },
  };
}
