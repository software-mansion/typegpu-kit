import { bindings, targets, post, type Frame, type SizeSource } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

const State = d.struct({ retained: d.f32, glow: d.f32, vertical: d.f32 });
export function createFeedback(
  root: TgpuRoot,
  size: SizeSource,
  glow: post.Rendered,
  options: { source: post.Rendered },
) {
  const { source } = options;
  const screen = targets.create(root, size, {
    a: { format: 'rgba16float', sampled: true },
    b: { format: 'rgba16float', sampled: true },
  });
  const state = { retained: 0, glow: 0, vertical: 0 };
  const uniform = root.createUniform(State, state).$name('afterimage feedback');
  const sampler = root.createSampler({ minFilter: 'linear', magFilter: 'linear' });

  const pair = targets.pair(screen.a, screen.b);
  const lightMap = bindings.layout({ glow: { texture: d.texture2d(d.f32) } }).bind({ glow });
  const fragment = (uv: d.v2f) => {
    'use gpu';
    const current = post.sample(uv).xyz;
    const light = std.textureSampleLevel(lightMap.$.glow, sampler.$, uv, 0).xyz;
    let color = current + light * uniform.$.glow;
    if (uniform.$.retained > 0) {
      const texel = d.vec2f(0, 1) / d.vec2f(std.textureDimensions(pair.read.$));
      const above = std.textureSampleLevel(pair.read.$, sampler.$, uv - texel, 0).xyz;
      const below = std.textureSampleLevel(pair.read.$, sampler.$, uv + texel, 0).xyz;
      const previous = std.textureSampleLevel(pair.read.$, sampler.$, uv, 0).xyz;
      const filtered = std.mix(
        previous,
        previous * 0.5 + (above + below) * 0.25,
        uniform.$.vertical,
      );
      color = std.max(color, filtered * uniform.$.retained);
    }
    return d.vec4f(color, 1);
  };
  const effect = post.create(root, {
    source,
    format: pair.write.format,
    fragment,
    shared: [pair.read, lightMap],
  });
  let valid = false;
  return {
    initAsync: effect.initAsync,
    get output() {
      return pair.write.output;
    },
    reset() {
      valid = false;
    },
    record(frame: Frame, values: { halfLife: number; bloom: number; vertical: number }) {
      if (screen.fit()) valid = false;
      state.retained =
        valid && values.halfLife > 0 ? Math.exp((-Math.LN2 * frame.dt) / values.halfLife) : 0;
      state.glow = values.bloom;
      state.vertical = values.vertical;
      uniform.write(state);
      effect.record(frame, pair.write.view);
      frame.onSettle(pair.swap);
      frame.onSettle((outcome) => {
        if (outcome === 'submitted') valid = true;
      });
    },

    destroy() {
      screen.destroy();
    },
  };
}
