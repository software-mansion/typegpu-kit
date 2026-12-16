import { buttons, file } from '../ui.ts';

export const ui = {
  walk: buttons(
    {
      forward: { label: '▲', name: 'walk forward', keys: ['KeyW', 'ArrowUp'], held: true },
      back: { label: '▼', name: 'walk back', keys: ['KeyS', 'ArrowDown'], held: true },
      left: { label: '◀', name: 'strafe left', keys: ['KeyA', 'ArrowLeft'], held: true },
      right: { label: '▶', name: 'strafe right', keys: ['KeyD', 'ArrowRight'], held: true },
      up: { label: '↑', name: 'rise', keys: ['KeyE'], held: true },
      down: { label: '↓', name: 'crouch', keys: ['KeyQ'], held: true },
      fast: { label: 'run', name: 'walk faster', keys: ['ShiftLeft', 'ShiftRight'], held: true },
    },
    {
      left: [
        [null, 'forward', null],
        ['left', 'back', 'right'],
      ],
      right: [['up'], ['down']],
    },
  ),
  splat: file('Drop or load splat (.ply, .spz, .splat, .sog)', {
    accept: ['.ply', '.spz', '.splat', '.sog'],
  }),
};
