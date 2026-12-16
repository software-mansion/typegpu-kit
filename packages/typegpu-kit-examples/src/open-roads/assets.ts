import { glb } from '../assets.ts';
import { MODELS } from './tiles.ts';

/** Tiles, buildings, cars and plants from Kenney's CC0 kits, a part each. */
export const assets = { models: glb('models/kit.glb', { parts: MODELS }) };
