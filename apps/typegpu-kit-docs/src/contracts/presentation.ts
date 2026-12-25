import type { ModuleContract, OptionField, Options } from './contract.ts';

/**
 * The fields a card shows first in an options table long enough to fold, by module id and type
 * name. The rest go under "Advanced options". A field left out here is never lost, and the fields a
 * call must give always show. A table that isn't listed shows every field. The Markdown lists every
 * field whatever this says.
 */
export const commonFields: Readonly<Record<string, Readonly<Record<string, readonly string[]>>>> = {
  'kit/passes': {
    Plan: [
      'color',
      'resolve',
      'clearColor',
      'depth',
      'camera',
      'fills',
      'motion',
      'outputs',
      'shared',
    ],
  },
  'kit/instances': {
    KindOptions: ['host', 'device', 'transform', 'place', 'visible', 'material'],
    FromOptions: ['blend', 'shade', 'cull', 'material', 'visible'],
    RendererOptions: ['blend', 'shade', 'cull', 'from', 'to', 'eye'],
  },
  'kit/lighting': {
    ShadowOptions: ['extent', 'center', 'cascades', 'far', 'size', 'filter'],
    PointShadowOptions: ['count', 'size', 'filter'],
  },
  'kit/particles': {
    Options: ['particle', 'camera', 'blend', 'update', 'born', 'shade', 'settings', 'soft'],
    PoolOptions: ['particle', 'update', 'born', 'settings'],
    SpriteOptions: ['blend', 'place', 'shade'],
  },
  'kit/taa': {
    Options: ['motion', 'camera', 'reactive', 'settings'],
  },
};

/** A table of this many fields or fewer never folds. */
export const FOLDS_PAST = 6;

/** Whether a call can need the field: it is required, or one of the alternatives requires it. */
const needed = (table: Options, field: OptionField) =>
  !field.optional || !!table.alternatives?.some((way) => way.needs.includes(field.name));

/** A table's fields as the card shows them, each once and in order: the common ones, and the rest. */
export function foldFields(module: ModuleContract, table: Options) {
  const listed = commonFields[module.id]?.[table.name];
  if (!listed || table.fields.length <= FOLDS_PAST) return { common: table.fields, advanced: [] };

  const common = table.fields.filter(
    (field) => needed(table, field) || listed.includes(field.name),
  );
  return { common, advanced: table.fields.filter((field) => !common.includes(field)) };
}
