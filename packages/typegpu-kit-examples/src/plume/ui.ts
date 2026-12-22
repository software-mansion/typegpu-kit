import { file } from '../ui.ts';

export const ui = {
  splat: file('Drop or load splat (.ply, .spz, .splat, .sog)', {
    accept: ['.ply', '.spz', '.splat', '.sog'],
  }),
};
