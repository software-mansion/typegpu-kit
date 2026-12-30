// The balance's wheels: each chases its digit no faster than an eye can follow, and settles in turn

/** Wheels on the counter. */
export const WHEELS = 5;
/** Digits a second a wheel turns at most. */
const FASTEST = 20;
/** How quickly the first wheel closes on its digit, a second, and how much slower each next one. */
const CATCH = { first: 17, next: 1.5 };
/** Seconds of its turning a wheel's smear shows. */
const SHUTTER = 1 / 110;

/** Where wheel `place` stands on a counter, 0 for the units: each turns as the one below passes 9. */
const wheelAt = (shown: number, place: number) => {
  const turns = shown / 10 ** place;
  if (place === 0) return turns % 10;
  const whole = Math.floor(turns);
  const carry = Math.max((turns - whole - (1 - 10 ** -place)) * 10 ** place, 0);
  return (whole + carry) % 10;
};

/** Digits from `at` to `goal`, going `way`. */
const turnsTo = (goal: number, at: number, way: number) => ((((goal - at) * way) % 10) + 10) % 10;

export function createWheels(start: number) {
  const wheels = Array.from({ length: WHEELS }, (_, i) => ({
    /** The digit it shows, between two while it turns, and how many its smear spans. */
    at: wheelAt(start, WHEELS - 1 - i),
    smear: 0,
    /** The way it turns, 1 for up. */
    way: 1,
  }));
  let last = start;
  let way = 1;
  let drawn = false;

  return {
    /** The wheels, the leading one first. */
    wheels,

    /** Turns the wheels toward the digits of `aim`, the way `shown` goes. Returns whether any moved. */
    turn(dt: number, shown: number, aim: number) {
      if (shown !== last) way = Math.sign(shown - last);
      last = shown;
      let moved = !drawn;
      drawn = true;
      wheels.forEach((wheel, i) => {
        const goal = wheelAt(aim, WHEELS - 1 - i);
        let left = turnsTo(goal, wheel.at, way);
        // Late when the balance turns back, it meets its digit rather than go all the way round
        if (wheel.way !== way) {
          if (left > 5) left = turnsTo(goal, wheel.at, wheel.way);
          else wheel.way = way;
        }
        // A hair past its digit is there, not a turn away
        if (left < 0.002 || left > 9.95) {
          left = 0;
          wheel.way = way;
        }
        moved ||= wheel.at !== goal || wheel.smear !== 0;
        const most = FASTEST * dt;
        const step = Math.min(left * (1 - Math.exp(-(CATCH.first - i * CATCH.next) * dt)), most);
        wheel.at = left === 0 ? goal : (wheel.at + step * wheel.way + 10) % 10;
        wheel.smear = dt > 0 ? ((step * wheel.way) / dt) * SHUTTER : 0;
      });
      return moved;
    },
  };
}
