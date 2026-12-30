import { d } from 'typegpu';
import type { Figure } from './act.ts';
import type { V3 } from './math.ts';
import { toWorld, type Staging } from './staging.ts';

/**
 * The parts of a performer that push the cloth, as the round cones `Limb` holds. Gloves that have
 * seized the velvet push it no more.
 */
export function limbsOf(figure: Figure, rabbit: boolean, seized: boolean, staging: Staging) {
  const at = (v: V3) => d.vec3f(...toWorld(staging, v));
  const r = (radius: number) => radius * staging.near;
  const glove = seized ? 0 : 1;
  const from = (base: V3, v: V3) => at([base[0] + v[0], base[1] + v[1], base[2] + v[2]]);
  const { head, hips, chest, nose, ears, hands } = figure;
  const body = { base: at(hips), baseRadius: r(0.17), tip: at(chest), tipRadius: r(0.13) };
  const skull = { base: at(head), baseRadius: r(0.15), tip: at(head), tipRadius: r(0.15) };
  if (rabbit) {
    return [
      body,
      skull,
      { base: at(head), baseRadius: r(0.05), tip: from(head, ears[0]), tipRadius: r(0.055) },
      { base: at(head), baseRadius: r(0.05), tip: from(head, ears[1]), tipRadius: r(0.055) },
      { base: at(chest), baseRadius: r(0.05), tip: at(hands[1]), tipRadius: r(0.06) },
    ];
  }
  return [
    body,
    skull,
    { base: at(head), baseRadius: r(0.06), tip: from(head, nose), tipRadius: r(0.08) },
    {
      base: at(chest),
      baseRadius: r(0.05 * glove),
      tip: at(hands[0]),
      tipRadius: r(0.066 * glove),
    },
    {
      base: at(chest),
      baseRadius: r(0.05 * glove),
      tip: at(hands[1]),
      tipRadius: r(0.066 * glove),
    },
  ];
}
