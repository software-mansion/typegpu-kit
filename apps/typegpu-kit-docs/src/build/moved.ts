/**
 * Pages that moved, by their old path, each with where its content is: the site redirects the old
 * address there, and the old Markdown file stays as a pointer.
 */
export const moved: Readonly<Record<string, string>> = {
  'kit/baker': 'kit/images/#baker',
  'kit/counters': 'kit/readback/#counters',
  'kit/events': 'kit/readback/#counters',
  'kit/fxaa': 'kit/post/#fxaa',
  'kit/hosting': 'kit/web/#hosting',
  'kit/live-lists': 'kit/lists/',
  'kit/mesh-pool': 'kit/meshes/#mesh-pool',
  'kit/mipmaps': 'kit/images/#mipmaps',
  'kit/shadows': 'kit/lighting/#shadows',
};
