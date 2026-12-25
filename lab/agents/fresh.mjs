// Written after the redesign, before reading how the docs answer them
export const questions = [
  ['toon', 'Cartoon cel shading', ['toon', 'cel shading', 'cartoon'], [/shading\./, /lighting\.create|with\(/]],
  ['mirror', 'A shiny metal ball that reflects its surroundings', ['reflection', 'metallic', 'mirror'], [/environment\.create/, /metallic/]],
  ['dispose', 'Free the GPU memory when the user leaves the page', ['dispose', 'cleanup', 'memory leak'], [/destroy\(\)/]],
  ['safari', 'What to look out for on Safari', ['safari', 'webkit', 'ios'], [/Safari/, /WGSL|limit|bug|workaround/i]],
  ['day-sky', 'A blue daytime sky with a sun in it', ['sky', 'sun', 'daylight'], [/environment\.daylight/, /background\(/]],
  ['stars', 'Stars in the night sky', ['stars', 'night'], [/environment\.stars|stars\(/]],
  ['ortho', 'An isometric orthographic camera', ['orthographic', 'isometric'], [/cameras\.(custom|define)/]],
  ['tooltip', 'Put an HTML tooltip over an object', ['tooltip', 'screen position', 'html'], [/projectAt/]],
  ['split', 'Split screen for two players', ['split screen', 'viewport'], [/viewport/, /camera/]],
  ['dt', 'Move at the same speed at 60 and 144 Hz', ['delta time', 'frame rate', 'speed'], [/frame\.dt/]],
  ['remove', 'Remove an enemy when it dies', ['remove', 'despawn', 'delete'], [/\.remove\(/]],
  ['hide', 'Hide an object without deleting it', ['hide', 'invisible', 'visible'], [/visible/]],
  ['emissive', 'Make the lamp itself look bright and glowing', ['emissive', 'emission', 'glow'], [/emission/, /bloom/]],
  ['vertex-color', 'The mesh has colours per vertex', ['vertex colour', 'vertex color', 'attribute'], [/extra/, /carry/]],
  ['grass', 'A field of grass swaying in the wind', ['grass', 'wind', 'sway'], [/deform/, /instances\.define/]],
  ['water', 'A water surface with waves', ['water', 'waves', 'ocean'], [/lake\.ts|ocean/]],
  ['dashes', 'A dashed line along a path', ['dashed', 'dash', 'line'], [/lines\.create/, /dash/]],
  ['stutter', 'The first seconds stutter', ['stutter', 'hitch', 'jank'], [/pipelines\.compile/]],
  ['indirect', 'Draw only the rows a compute shader picked', ['indirect', 'draw indirect'], [/lists\.\w+/, /draws/]],
  ['acne', 'Striped dark patterns on surfaces in the light', ['shadow acne', 'stripes', 'self-shadow', 'bias'], [/bias/, /lift/]],
  ['drag', 'Drag an object across the floor with the mouse', ['drag', 'mouse', 'pointer'], [/rayAt/, /hitHeight/]],
  ['background', 'Change the background colour', ['background colour', 'background color', 'clear color'], [/clearColor/]],
];
export const held = new Set();
export const modules = { toon: 'shading|lighting', mirror: 'environment', dispose: 'owner|destroy|pipelines', safari: 'platforms|web', 'day-sky': 'environment', stars: 'environment', ortho: 'cameras', tooltip: 'web|view|cameras', split: 'passes|cameras|finish', dt: 'clock|frames', remove: 'instances|table', hide: 'instances|visible', emissive: 'bloom|materials', 'vertex-color': 'pool|meshPool', grass: 'instances|deform', water: 'fireworks|ocean', dashes: 'lines', stutter: 'pipelines', indirect: 'lists', acne: 'lighting', drag: 'web|cameras', background: 'passes' };
