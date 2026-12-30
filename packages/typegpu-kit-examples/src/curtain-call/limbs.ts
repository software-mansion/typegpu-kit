import { d } from 'typegpu';
import type { Figure } from './act.ts';
import type { V3 } from './math.ts';

/**
 * The parts of a performer that push the cloth, as the round cones `Limb` holds, on a stage `lift`
 * above its place in the wide window.
 */
export function limbsOf(figure: Figure, rabbit: boolean, lift: number) {
  const at = (v: V3) => d.vec3f(v[0], v[1] + lift, v[2]);
  const from = (base: V3, v: V3) => at([base[0] + v[0], base[1] + v[1], base[2] + v[2]]);
  const { head, hips, chest, nose, ears, hands } = figure;
  const body = { base: at(hips), baseRadius: 0.17, tip: at(chest), tipRadius: 0.13 };
  const skull = { base: at(head), baseRadius: 0.15, tip: at(head), tipRadius: 0.15 };
  if (rabbit) {
    return [
      body,
      skull,
      { base: at(head), baseRadius: 0.05, tip: from(head, ears[0]), tipRadius: 0.055 },
      { base: at(head), baseRadius: 0.05, tip: from(head, ears[1]), tipRadius: 0.055 },
      { base: at(chest), baseRadius: 0.05, tip: at(hands[1]), tipRadius: 0.06 },
    ];
  }
  return [
    body,
    skull,
    { base: at(head), baseRadius: 0.06, tip: from(head, nose), tipRadius: 0.08 },
    { base: at(chest), baseRadius: 0.05, tip: at(hands[0]), tipRadius: 0.066 },
    { base: at(chest), baseRadius: 0.05, tip: at(hands[1]), tipRadius: 0.066 },
  ];
}
