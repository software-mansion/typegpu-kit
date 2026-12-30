// The balance's wheels: each chases its digit no faster than an eye can follow, and settles in turn

/** Wheels on the counter. */
export const WHEELS = 5;
/** Digits a second a wheel turns at most. */
const FASTEST = 22;
/** How quickly the first wheel closes on its digit, a second, and how much slower each next one. */
const CATCH = { first: 17, next: 1.5 };
/** Seconds of its turning a wheel's smear shows. */
const SHUTTER = 1 / 34;

/** Where wheel `place` stands on a counter, 0 for the units: each turns as the one below passes 9. */
const wheelAt = (shown: number, place: number) => {
  const turns = shown / 10 ** place;
  if (place === 0) return turns % 10;
  const whole = Math.floor(turns);
  const carry = Math.max((turns - whole - (1 - 10 ** -place)) * 10 ** place, 0);
  return (whole + carry) % 10;
};

export function createWheels(start: number) {
  const wheels = Array.from({ length: WHEELS }, (_, i) => ({
    /** The digit it shows, between two while it turns, and how many its smear spans. */
    at: wheelAt(start, WHEELS - 1 - i),
    smear: 0,
  }));
  let last = start;
  let way = 1;

  return {
    /** The wheels, the leading one first. */
    wheels,

    /** Turns the wheels toward `shown`, the way the balance goes. */
    turn(dt: number, shown: number) {
      if (shown !== last) way = Math.sign(shown - last);
      last = shown;
      wheels.forEach((wheel, i) => {
        const goal = wheelAt(shown, WHEELS - 1 - i);
        let left = ((((goal - wheel.at) * way) % 10) + 10) % 10;
        // A hair past its digit is there, not a turn away
        if (left < 0.002 || left > 9.95) left = 0;
        const most = FASTEST * dt;
        const step = Math.min(left * (1 - Math.exp(-(CATCH.first - i * CATCH.next) * dt)), most);
        wheel.at = left === 0 ? goal : (wheel.at + step * way + 10) % 10;
        wheel.smear = dt > 0 ? ((step * way) / dt) * SHUTTER : 0;
      });
    },
  };
}
