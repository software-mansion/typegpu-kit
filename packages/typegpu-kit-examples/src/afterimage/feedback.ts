import { bindings, history, post, type Frame, type SizeSource } from '@typegpu/kit';
import { d, std, type TgpuRoot } from 'typegpu';

const State = d.struct({ retained: d.f32, glow: d.f32, vertical: d.f32 });
export function createFeedback(
  root: TgpuRoot,
  size: SizeSource,
  glow: post.Rendered,
  options: { source: post.Rendered },
) {
  const { source } = options;
  const trail = history.texture(root, size, { format: 'rgba16float', sampled: true });
  const state = { retained: 0, glow: 0, vertical: 0 };
  const uniform = root.createUniform(State, state).$name('afterimage feedback');
  const sampler = root.createSampler({ minFilter: 'linear', magFilter: 'linear' });

  const lightMap = bindings.layout({ glow: { texture: d.texture2d(d.f32) } }).bind({ glow });
  const fragment = (uv: d.v2f) => {
    'use gpu';
    const current = post.sample(uv).xyz;
    const light = std.textureSampleLevel(lightMap.$.glow, sampler.$, uv, 0).xyz;
    let color = current + light * uniform.$.glow;
    if (uniform.$.retained > 0) {
      const texel = d.vec2f(0, 1) / d.vec2f(std.textureDimensions(trail.before.$));
      const above = std.textureSampleLevel(trail.before.$, sampler.$, uv - texel, 0).xyz;
      const below = std.textureSampleLevel(trail.before.$, sampler.$, uv + texel, 0).xyz;
      const previous = std.textureSampleLevel(trail.before.$, sampler.$, uv, 0).xyz;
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
    format: 'rgba16float',
    fragment,
    shared: [trail.before, lightMap],
  });
  return {
    initAsync: effect.initAsync,
    get output() {
      return trail.now.output;
    },
    reset: trail.reset,
    record(frame: Frame, values: { halfLife: number; bloom: number; vertical: number }) {
      const kept = trail.turn(frame);
      state.retained =
        kept && values.halfLife > 0 ? Math.exp((-Math.LN2 * frame.dt) / values.halfLife) : 0;
      state.glow = values.bloom;
      state.vertical = values.vertical;
      uniform.write(state);
      effect.record(frame, trail.now);
    },

    destroy: trail.destroy,
  };
}
