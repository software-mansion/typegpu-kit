import { glb } from '../assets.ts';
import { MODELS } from './tiles.ts';

/** Tiles, trees and rocks from Kenney's Road Block Kit, a part each. */
export const assets = { models: glb('models/tiles.glb', { parts: MODELS }) };
