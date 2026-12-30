import { examples } from '../src/index.ts';
import { describeExample, type Setup } from './utils/examples.ts';

const half = () => 0.5;
/** Fewer things for a small test, or a step of a frame longer than the simulation's. */
const setups: Record<string, Setup> = {
  fireworks: { options: { random: half }, gap: 0.05 },
  // 40 frames a second, so the first frame after the warm-up steps once
  fishtank: { gap: 0.025 },
  forest: { options: { trees: 40 }, gap: 0.05 },
  // Three steps of the embers
  lattice: { gap: 0.05 },
  liquidity: { options: { columns: 128 }, gap: 0.05 },
  'open-roads': { options: { size: 32 } },
  'quiver-trees': { options: { count: 60 }, gap: 0.05 },
  'robot-arm': { gap: 0.05 },
  skeletons: { options: { count: 8 }, gap: 0.05 },
  'slime-mould': { options: { grid: 64, count: 50_000 } },
  spider: { gap: 0.05 },
  stampede: { options: { count: 256, random: half }, gap: 0.05 },
  'star-map': { options: { count: 256 }, gap: 0.05 },
};

for (const { key } of examples) describeExample(key, setups[key]);
