// The account: what comes and goes, and the wheels that count it

/** The most the note's wheels and dial can show. */
export const MOST = 99_999;
/** What the idle loop starts from, and what its hat costs. */
const OPENING = 78_204;
const HAT = 61_250;
/** Seconds the wheels take to an entry. */
const ROLL = 0.95;

/** Things a toad buys, and the most each costs as a share of the balance. */
const WANTS: readonly (readonly [string, number])[] = [
  ['ONE VERY SMALL HAT', 0.45],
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
  'HAT RETURNED',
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
  /** What the wheels roll from, and seconds since they began. */
  let from = OPENING;
  let rolled = ROLL;
  let bought = 0;
  let found = 0;

  const book = (item: string, amount: number): Entry => {
    const next = Math.min(Math.max(balance + amount, 0), MOST);
    const moved = next - balance;
    balance = next;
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
    get balance() {
      return balance;
    },

    /** The idle loop's two entries. */
    buyHat: () => book('ONE VERY SMALL HAT', OPENING - HAT - balance),
    returnHat: () => book('HAT RETURNED', OPENING - balance),

    spend(): Entry {
      if (balance === 0) return { item: 'INSUFFICIENT FLIES', amount: 0 };
      const [item, most] = WANTS[bought++ % WANTS.length]!;
      const price = Math.max(Math.round(balance * most * (0.75 + 0.25 * Math.random())), 900);
      return book(item, -price);
    },

    deposit(): Entry {
      if (balance === MOST) return { item: 'POND IS FULL', amount: 0 };
      const item = WINDFALLS[found++ % WINDFALLS.length]!;
      return book(item, Math.round(16_000 + 14_000 * Math.random()));
    },

    /** Winds the balance by a share of the dial, at once. */
    wind(share: number) {
      balance = Math.round(Math.min(Math.max(balance + share * MOST, 0), MOST));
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

/** Where wheel `place` stands, 0 for the units: each turns as the one below passes 9. */
export const wheelAt = (shown: number, place: number) => {
  const turns = shown / 10 ** place;
  if (place === 0) return turns % 10;
  const whole = Math.floor(turns);
  const carry = Math.max((turns - whole - (1 - 10 ** -place)) * 10 ** place, 0);
  return (whole + carry) % 10;
};
