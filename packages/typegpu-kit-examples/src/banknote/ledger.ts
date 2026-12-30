// The account: what comes and goes, and the wheels that count it

/** The most the note's wheels and dial can show. */
export const MOST = 99_999;
/** What the idle loop starts from, and what its hat costs. */
const OPENING = 78_204;
const HAT = 61_250;
/** How far past either end the dial turns, so that an end is easy to hold. */
const SLACK = 0.05 * MOST;
/** Seconds the wheels take to an entry. */
const ROLL = 0.85;
/** The share of that after which the wheels go for their last digits. */
const SETTLE = 0.42;
/** The entries that bring the sitter a hat and take it away. */
export const HAT_BOUGHT = 'ONE VERY SMALL HAT';
export const HAT_RETURNED = 'HAT RETURNED';

/** The least a purchase costs, so that a few of them empty the account. */
const CHEAPEST = 6_500;
/** Things a toad buys, and the most each costs as a share of the balance. */
const WANTS: readonly (readonly [string, number])[] = [
  [HAT_BOUGHT, 0.45],
  ['LILY PAD, POND VIEW', 0.5],
  ['FLIES, SINGLE ORIGIN', 0.3],
  ['A SECOND YACHT', 0.6],
  ['MUD, IMPORTED', 0.35],
  ['WIG POWDER, 40 KG', 0.4],
  ['A PORTRAIT OF HIMSELF', 0.5],
];
const WINDFALLS = [
  'FOUND IN A SWAMP',
  'INHERITED ONE BOG',
  HAT_RETURNED,
  'INTEREST ON TADPOLES',
  'SOLD A PUDDLE',
];

export interface Entry {
  readonly item: string;
  readonly amount: number;
}

const grouped = (value: number) => String(value).replace(/\B(?=(\d{3})+$)/g, ',');

/** An amount as the note prints it. */
export const signed = (amount: number) =>
  amount === 0 ? '0' : `${amount < 0 ? '-' : '+'}${grouped(Math.abs(amount))}`;

export function createLedger() {
  let balance = OPENING;
  let shown = OPENING;
  /** Where the dial is, up to `SLACK` past the balance's ends. */
  let dial = OPENING;
  /** What the wheels roll from, and seconds since they began. */
  let from = OPENING;
  let rolled = ROLL;
  let bought = 0;
  let found = 0;

  const book = (item: string, amount: number): Entry => {
    const next = Math.min(Math.max(balance + amount, 0), MOST);
    const moved = next - balance;
    balance = next;
    dial = next;
    from = shown;
    rolled = 0;
    return { item, amount: moved };
  };

  return {
    opening: OPENING,
    /** The balance on the wheels, on its way to the account's. */
    get shown() {
      return shown;
    },
    /** What the wheels turn toward: the balance on its way, then at its end. */
    get aim() {
      return rolled > ROLL * SETTLE ? balance : shown;
    },
    get balance() {
      return balance;
    },

    /** The idle loop's two entries. */
    buyHat: () => book(HAT_BOUGHT, OPENING - HAT - balance),
    returnHat: () => book(HAT_RETURNED, OPENING - balance),
    /** Sets the balance back to what the idle loop starts from. */
    settle: () => book('DEBTS FORGIVEN', OPENING - balance),

    spend(): Entry {
      if (balance === 0) return { item: 'INSUFFICIENT FLIES', amount: 0 };
      const [item, most] = WANTS[bought++ % WANTS.length]!;
      const price = Math.max(Math.round(balance * most * (0.75 + 0.25 * Math.random())), CHEAPEST);
      return book(item, -price);
    },

    deposit(): Entry {
      if (balance === MOST) return { item: 'POND IS FULL', amount: 0 };
      const item = WINDFALLS[found++ % WINDFALLS.length]!;
      return book(item, Math.round(16_000 + 14_000 * Math.random()));
    },

    /** Winds the balance by a share of the dial, at once. */
    wind(share: number) {
      dial = Math.min(Math.max(dial + share * MOST, -SLACK), MOST + SLACK);
      balance = Math.round(Math.min(Math.max(dial, 0), MOST));
      from = balance;
    },

    /** Rolls the wheels toward the balance, quick to start and slow to settle. */
    roll(dt: number) {
      rolled = Math.min(rolled + dt, ROLL);
      const left = (1 - rolled / ROLL) ** 3;
      shown = balance + (from - balance) * left;
      return shown;
    },
  };
}
