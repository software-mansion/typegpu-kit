import {
  AttachedPluginData,
  ExpressiveCode,
  ExpressiveCodeTheme,
} from '@astrojs/starlight/expressive-code';

const CUT_RE = /^\s*\/\/\s*---cut(?:-(?:before|after|start|end))?---\s*$/;
const DIRECTIVE_RE = /^\s*\/\/\s*(?:@\w+|\^[?|!^]*\s*$)/;
const DECLARE_RE = /\bdeclare\s+(?:const|let|var|function)\b/;
const ERROR_DIRECTIVE_RE = /^\s*\/\/\s*@(?:errors|noErrors)\b/m;

/**
 * Extract a clean, runnable full snippet from a `ts twoslash` code block when its hidden
 * cut regions hold real setup (imports, root/surface setup, teardown) rather than `declare` stubs.
 *
 * @param {string} raw
 * @returns {{ code: string; lines: number } | null}
 */
export function extractFullSnippet(raw) {
  const rawLines = raw.split('\n');
  if (!rawLines.some((line) => CUT_RE.test(line))) return null;
  if (DECLARE_RE.test(raw) || ERROR_DIRECTIVE_RE.test(raw)) return null;

  // Compute visible line count (same rules as Twoslash) to ensure the full view adds real setup
  let visible = [...rawLines];
  const cutBefore = visible.findLastIndex((line) =>
    /^\s*\/\/\s*---cut(?:-before)?---\s*$/.test(line),
  );
  if (cutBefore >= 0) visible = visible.slice(cutBefore + 1);
  const cutAfter = visible.findIndex((line) => /^\s*\/\/\s*---cut-after---\s*$/.test(line));
  if (cutAfter >= 0) visible = visible.slice(0, cutAfter);
  const visibleKept = [];
  let inHidden = false;
  for (const line of visible) {
    if (/^\s*\/\/\s*---cut-start---\s*$/.test(line)) inHidden = true;
    else if (/^\s*\/\/\s*---cut-end---\s*$/.test(line)) inHidden = false;
    else if (!inHidden && !DIRECTIVE_RE.test(line)) visibleKept.push(line);
  }
  const visibleCount = visibleKept.filter((line) => line.trim()).length;

  // Strip only Twoslash cut and directive lines from the full source
  const cleaned = [];
  for (const line of rawLines) {
    if (CUT_RE.test(line) || DIRECTIVE_RE.test(line)) continue;
    // Collapse consecutive blank lines created around removed cut markers
    if (!line.trim() && cleaned.length > 0 && !cleaned[cleaned.length - 1].trim()) continue;
    cleaned.push(line);
  }
  while (cleaned.length > 0 && !cleaned[0].trim()) cleaned.shift();
  while (cleaned.length > 0 && !cleaned[cleaned.length - 1].trim()) cleaned.pop();

  const fullNonBlank = cleaned.filter((line) => line.trim()).length;
  if (fullNonBlank - visibleCount < 2) return null;

  return { code: cleaned.join('\n'), lines: cleaned.length };
}

/**
 * Find the first `<pre>` element inside an Expressive Code HAST tree.
 *
 * @param {any} node
 * @returns {any | null}
 */
function findPre(node) {
  if (!node || typeof node !== 'object') return null;
  if (node.type === 'element' && node.tagName === 'pre') return node;
  if (Array.isArray(node.children)) {
    for (const child of node.children) {
      const found = findPre(child);
      if (found) return found;
    }
  }
  return null;
}

/**
 * Find the `<figure>` frame element inside a rendered Expressive Code block AST.
 *
 * @param {any} node
 * @returns {any | null}
 */
function findFigure(node) {
  if (!node || typeof node !== 'object') return null;
  if (node.type === 'element' && node.tagName === 'figure') return node;
  if (Array.isArray(node.children)) {
    for (const child of node.children) {
      const found = findFigure(child);
      if (found) return found;
    }
  }
  return null;
}

/**
 * Expressive Code plugin that attaches a "Full snippet" toggle to runnable `ts twoslash`
 * blocks with hidden `// ---cut---` setup, keeping the Copy button synced to the active view.
 *
 * Must be placed BEFORE `ecTwoSlash(...)` in `ec.config.mjs` `plugins`.
 *
 * @param {{ theme: any }} options
 * @returns {import('@astrojs/starlight/expressive-code').ExpressiveCodePlugin}
 */
export function fullSnippetPlugin({ theme }) {
  /** @type {AttachedPluginData<{ code: string; lines: number } | null>} */
  const fullData = new AttachedPluginData(() => null);
  /** @type {ExpressiveCode | null} */
  let highlighter = null;

  const getHighlighter = () => {
    highlighter ??= new ExpressiveCode({
      themes: [new ExpressiveCodeTheme(theme)],
      frames: false,
      textMarkers: false,
    });
    return highlighter;
  };

  return {
    name: 'full-snippet',
    baseStyles: `
      .expressive-code .frame pre.ec-full[hidden],
      .expressive-code .frame pre.ec-short[hidden] {
        display: none;
      }
      .expressive-code .ec-full-bar {
        display: flex;
        align-items: center;
        border-top: 1px solid var(--rule);
        padding: 4px 18px 2px;
      }
      .expressive-code .ec-full-btn {
        appearance: none;
        border: 0;
        background: transparent;
        padding: 3px 0;
        font-family: var(--font-mono);
        font-size: 11.5px;
        letter-spacing: 0.01em;
        color: var(--muted);
        cursor: pointer;
        transition: color 0.15s ease;
      }
      .expressive-code .ec-full-btn:hover,
      .expressive-code .ec-full-btn:focus-visible {
        color: var(--link);
      }
      .expressive-code .ec-full-btn[aria-expanded="true"] {
        color: var(--link);
      }
    `,
    jsModules: [
      `
      if (!window.__kitFullSnippetBound) {
        window.__kitFullSnippetBound = true;
        document.addEventListener('click', (event) => {
          const btn = event.target instanceof Element ? event.target.closest('.ec-full-btn') : null;
          if (!(btn instanceof HTMLButtonElement)) return;
          const figure = btn.closest('figure.frame');
          if (!figure) return;
          const shortPre = figure.querySelector(':scope > pre.ec-short');
          const fullPre = figure.querySelector(':scope > pre.ec-full');
          if (!shortPre || !fullPre) return;

          const expand = btn.getAttribute('aria-expanded') !== 'true';
          btn.setAttribute('aria-expanded', String(expand));
          btn.textContent = expand ? (btn.dataset.fullLabel ?? '− Short snippet') : (btn.dataset.shortLabel ?? '+ Full snippet');
          shortPre.toggleAttribute('hidden', expand);
          fullPre.toggleAttribute('hidden', !expand);

          const copyBtn = figure.querySelector(':scope > .copy > button');
          if (copyBtn instanceof HTMLElement) {
            if (copyBtn.dataset.shortCode === undefined && copyBtn.dataset.code !== undefined) {
              copyBtn.dataset.shortCode = copyBtn.dataset.code;
            }
            const nextCode = expand ? btn.dataset.fullCode : copyBtn.dataset.shortCode;
            if (nextCode !== undefined) copyBtn.dataset.code = nextCode;
          }
        });
      }
      `,
    ],
    hooks: {
      preprocessCode({ codeBlock }) {
        if (codeBlock.language !== 'ts' && codeBlock.language !== 'tsx') return;
        if (!/\btwoslash\b/.test(codeBlock.meta)) return;
        const extracted = extractFullSnippet(codeBlock.code);
        if (extracted) fullData.setFor(codeBlock, extracted);
      },
      async postprocessRenderedBlock({ codeBlock, renderData }) {
        const full = fullData.getOrCreateFor(codeBlock);
        if (!full) return;

        const figure = findFigure(renderData.blockAst);
        if (!figure || !Array.isArray(figure.children)) return;
        const shortPre = figure.children.find(
          (child) => child.type === 'element' && child.tagName === 'pre',
        );
        if (!shortPre) return;

        // Render the full snippet using the exact same Shiki theme
        const rendered = await getHighlighter().render({
          code: full.code,
          language: codeBlock.language,
        });
        const fullPre = findPre(rendered.renderedGroupAst);
        if (!fullPre) return;

        // Mark short vs full <pre>
        const shortClasses = Array.isArray(shortPre.properties.className)
          ? shortPre.properties.className
          : shortPre.properties.className
            ? [shortPre.properties.className]
            : [];
        shortPre.properties.className = [...shortClasses, 'ec-short'];

        const fullClasses = Array.isArray(fullPre.properties.className)
          ? fullPre.properties.className
          : fullPre.properties.className
            ? [fullPre.properties.className]
            : [];
        fullPre.properties.className = [...fullClasses, 'ec-full'];
        fullPre.properties.hidden = '';
        fullPre.properties.dataPagefindIgnore = '';

        // Insert full <pre> right after short <pre>
        const preIndex = figure.children.indexOf(shortPre);
        figure.children.splice(preIndex + 1, 0, fullPre);

        // Append subtle hairline toggle bar at bottom of the frame
        const shortLabel = `+ Full snippet (${full.lines} lines)`;
        const fullLabel = '− Short snippet';
        figure.children.push({
          type: 'element',
          tagName: 'div',
          properties: { className: ['ec-full-bar'], dataPagefindIgnore: '' },
          children: [
            {
              type: 'element',
              tagName: 'button',
              properties: {
                type: 'button',
                className: ['ec-full-btn'],
                ariaExpanded: 'false',
                dataShortLabel: shortLabel,
                dataFullLabel: fullLabel,
                dataFullCode: full.code.replace(/\r?\n/g, '\u007f'),
              },
              children: [{ type: 'text', value: shortLabel }],
            },
          ],
        });
      },
    },
  };
}
