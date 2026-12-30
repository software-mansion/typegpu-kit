// Reads TypeScript into the words an editor colours

/** What a token is, in the order shaders number them. */
export const KINDS = [
  'mark',
  'name',
  'keyword',
  'call',
  'type',
  'string',
  'number',
  'comment',
] as const;
export type Kind = (typeof KINDS)[number];

export interface Token {
  readonly text: string;
  readonly kind: Kind;
  /** Columns from the left, and levels its line is indented by. */
  readonly column: number;
  readonly depth: number;
}

const KEYWORDS = new Set(
  'as break const continue else export extends false for from function if import in interface let new null of readonly return true type typeof undefined while'.split(
    ' ',
  ),
);
/** A comment's word, a string, a number, a word, or a run of marks, each after spaces. */
const WORDS = /'[^']*'?|\d[\w.]*|\w+|[^\s\w']+/g;
const COMMENT = /^\s*(?:\/\*|\*|\/\/)/;

function kindOf(text: string, next: string | undefined): Kind {
  if (text.startsWith("'")) return 'string';
  if (/^\d/.test(text)) return 'number';
  if (!/^\w/.test(text)) return 'mark';
  if (KEYWORDS.has(text)) return 'keyword';
  if (next === '(') return 'call';
  return /^[A-Z][a-z]/.test(text) || /^(?:number|string|boolean)$/.test(text) ? 'type' : 'name';
}

/** The tokens of a line, left to right. */
export function tokensOf(line: string): Token[] {
  const depth = (line.length - line.trimStart().length) / 2;
  const comment = COMMENT.test(line);
  return [...line.matchAll(comment ? /\S+/g : WORDS)].map(({ 0: text, index: column }) => ({
    text,
    kind: comment ? 'comment' : kindOf(text, line[column + text.length]),
    column,
    depth,
  }));
}
