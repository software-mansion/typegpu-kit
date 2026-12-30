import { cameras, text, type Font } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';
import type { Air } from './air.ts';
import { GLOW, type Items } from './props.ts';

const COUNT = 32;

const Tag = d.struct({
  /** Aligned, since a uniform's rows stand 16 bytes apart. */
  item: d.align(16, d.u32),
  /** 1 for ink that the light falls on, 0 for letters as bright as their colour. */
  lit: d.f32,
});

export interface Word {
  readonly text: string;
  readonly item: number;
  /** In the item's own space, in metres. */
  readonly at: readonly [number, number, number];
  readonly em: number;
  readonly color: d.v3f;
  readonly lit?: boolean;
  readonly align?: 'left' | 'center' | 'right';
}

/** Words that stand on the slabs of the page and between them, and turn with them. */
export function createWords(root: TgpuRoot, font: Font, air: Air, items: Items) {
  const tags = root.createUniform(d.arrayOf(Tag, COUNT));
  const veiled = root.createUniform(d.f32);
  const values = Array.from({ length: COUNT }, () => ({ item: 0, lit: 1 }));
  const set = text.create(root, font, {
    capacity: COUNT,
    length: 56,
    label: 'words',
    place: (position, offset, glyph) => {
      'use gpu';
      const item = items.uniform.$[tags.$[glyph.label].item];
      const local = (position + d.vec3f(offset, 0)) * item.scale;
      const world =
        item.position + item.right * local.x + item.up * local.y + item.forward * local.z;
      return cameras.toClip(world);
    },
    shade: (fragment) => {
      'use gpu';
      const tag = tags.$[fragment.label];
      const ink =
        std.saturate(fragment.distance + 0.5) *
        fragment.color.w *
        std.mix(1 - veiled.$, 1, tag.lit);
      const item = items.uniform.$[tag.item];
      const light = air.lightAt(item.height);
      const facing = std.saturate(std.dot(item.forward, air.sun()));
      // Capped, or ink would fade in the sun
      const felt = std.min(
        (light.sun * (facing / Math.PI) + light.side) * air.exposure() + GLOW,
        d.vec3f(1),
      );
      // Pale words between the slabs carry a soft shade, to be read over cloud and sea
      const pale = std.step(0.5, fragment.color.x) * (1 - tag.lit) * fragment.color.w;
      const shade =
        std.smoothstep(-1, 0.25, fragment.round / std.max(fragment.reach, 1)) *
        0.55 *
        pale *
        (1 - veiled.$);
      return d.vec4f(
        fragment.color.xyz * std.mix(d.vec3f(1), felt, tag.lit) * ink,
        std.max(ink, shade),
      );
    },
  });
  let count = 0;

  return {
    set,
    /** Fades the words between the slabs, by 0 to 1. */
    veil(share: number) {
      veiled.write(share);
    },
    /** Replaces every word. */
    write(words: readonly Word[]) {
      words.forEach((word, k) => {
        values[k]!.item = word.item;
        values[k]!.lit = word.lit === false ? 0 : 1;
        set.write(k, word.text, {
          em: word.em,
          align: word.align ?? 'left',
          tracking: -0.015,
        });
        set.labels.patch({
          [k]: { position: [...word.at], color: d.vec4f(word.color, 1) },
        });
      });
      for (let k = words.length; k < count; k++) set.write(k, '', { em: 1 });
      count = words.length;
      tags.write(values);
    },
  };
}
