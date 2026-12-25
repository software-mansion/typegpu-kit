import { expect, it } from 'vitest';
import * as skins from '../../src/render/skins.ts';
import { blade, leg } from './leg.ts';

const flipped: skins.SkinData = {
  joints: leg.joints.toReversed().map((joint) => ({ ...joint, parent: -1 })),
};

it('rebinds a model by the names of its joints, and rejects a skin that binds them elsewhere', () => {
  const held = skins.attach({ meshes: [blade], images: [] }, leg, 'knee');
  expect(held.meshes[0].joints![0]).toBe(1);
  expect(skins.rebind(held, leg, flipped).meshes[0].joints![0]).toBe(0);

  const [hip, knee] = leg.joints;
  const elsewhere = { joints: [hip, { ...knee, inverseBind: hip.inverseBind }] };
  expect(() => skins.rebind(held, leg, elsewhere)).toThrow('in different places');
  expect(() => skins.rebind(held, leg, { joints: [hip] })).toThrow("no joint named 'knee'");
});

it('finds a joint by name, or lists the ones there are', () => {
  expect(skins.jointNamed(leg, 'knee')).toBe(1);
  expect(() => skins.jointNamed(leg, 'toe')).toThrow("it has 'hip', 'knee'.");
});
