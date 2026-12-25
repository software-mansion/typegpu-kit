import { d, type TgpuRoot } from 'typegpu';
import { instances, lighting, particles } from '../../src/index.ts';

declare const root: TgpuRoot;

// An inline hook needs no annotation, and a field its schema lacks is an error at the access
const Ember = particles.schema('Ember', { heat: d.f32 });
particles.create(root, {
  capacity: 64,
  step: 1 / 60,
  particle: Ember,
  update: (ember) => {
    'use gpu';
    ember.size *= ember.heat + ember.glow;
    return ember;
  },
});

instances.define('Fish', {
  host: { belly: d.vec3f },
  carry: (_, fish) => {
    'use gpu';
    return d.vec4f(fish.belly, fish.fins);
  },
});

lighting.create(root, {
  shading: {
    ambient: (material, point) => {
      'use gpu';
      return material.color * point.shade;
    },
  },
});
