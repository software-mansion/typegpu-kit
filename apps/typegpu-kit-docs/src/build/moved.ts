/**
 * Pages that moved, by their old path, each with where its content is: the site redirects the old
 * address there, and the old Markdown file stays as a pointer.
 */
export const moved: Readonly<Record<string, string>> = {
  'kit/ao': 'kit/environment/#ao',
  'kit/baker': 'kit/images/#baker',
  'kit/bindings': 'kit/targets/#bindings',
  'kit/clock': 'kit/frames/#clock',
  'kit/coroutines': 'kit/frames/#coroutines',
  'kit/counters': 'kit/readback/#counters',
  'kit/events': 'kit/readback/#counters',
  'kit/fxaa': 'kit/finish/#fxaa',
  'kit/gpu-debug': 'kit/testing/#gpu-debug',
  'kit/history': 'kit/passes/#history',
  'kit/hosting': 'kit/web/#hosting',
  'kit/impostors': 'kit/instances/#impostors',
  'kit/live-lists': 'kit/lists/',
  'kit/mesh-pool': 'kit/meshes/#mesh-pool',
  'kit/mipmaps': 'kit/images/#mipmaps',
  'kit/picker': 'kit/readback/#picker',
  'kit/poses': 'kit/instances/#poses',
  'kit/profiler': 'kit/testing/#profiler',
  'kit/shadows': 'kit/lighting/#shadows',
  'kit/sorter': 'kit/lists/#sorter',
  'kit/trails': 'kit/particles/#trails',
  'kit/video': 'kit/images/#video',
  'kit/workgroup': 'kit/lists/#workgroup',
};
