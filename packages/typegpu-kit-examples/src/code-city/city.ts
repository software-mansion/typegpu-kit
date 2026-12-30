// The editor shows this file, and its minimap is the city this
// file builds from it. Indentation is height. Comments are parks.

import { tokensOf, type Kind, type Token } from './lexer.ts';

/** The ground a line of code stands on, in columns of text. */
export const LINE = 1.8;
/** Storeys each level of indentation adds, and one's height. */
const STOREYS = 3;
export const STOREY = 1.1;
/** The column the city parts at, and the avenue it opens. */
const PARTS_AT = 20;
export const AVENUE = { x: PARTS_AT, half: 3.6 };

/** How tall a token stands among those of its depth. */
const STATURE: Readonly<Record<Kind, number>> = {
  keyword: 0.8,
  name: 1,
  call: 1.3,
  type: 0.9,
  string: 1.15,
  number: 1.5,
  mark: 0.35,
  comment: 0.1,
};

export interface Building extends Token {
  readonly row: number;
  readonly height: number;
  /** How far it moves aside for the avenue. */
  readonly aside: number;
}

/** The same word is as tall wherever it stands. */
function whimOf(text: string): number {
  let sum = 0;
  for (const letter of text) {
    sum += letter.charCodeAt(0);
  }
  return 0.7 + (sum % 11) / 14;
}

function heightOf(token: Token): number {
  const storeys = 2 + token.depth * STOREYS;
  const stature = STATURE[token.kind] * whimOf(token.text);
  return Math.max(0.25, storeys * stature * STOREY);
}

/** Moves a line's west and east sides off the avenue. */
function partingOf(tokens: readonly Token[]) {
  const middle = ({ column, text }: Token) => {
    return column + text.length / 2;
  };
  let [west, east] = [AVENUE.half, AVENUE.half];
  for (const token of tokens) {
    const end = token.column + token.text.length;
    if (middle(token) < PARTS_AT) {
      if (end > PARTS_AT) {
        west = AVENUE.half + end - PARTS_AT;
      }
    } else if (token.column < PARTS_AT) {
      east = AVENUE.half + PARTS_AT - token.column;
    }
  }
  return (token: Token) => {
    return middle(token) < PARTS_AT ? -west : east;
  };
}

/** Raises the city, a building to a token, a street to a line. */
export function raise(source: readonly string[]): Building[] {
  const city: Building[] = [];
  for (const [row, line] of source.entries()) {
    const tokens = tokensOf(line);
    const asideOf = partingOf(tokens);
    for (const token of tokens) {
      const height = heightOf(token);
      if (height > 0) {
        const aside = asideOf(token);
        city.push({ ...token, row, height, aside });
      }
    }
  }
  return city;
}
