import type { Chat } from './chat.ts';
import { NEVER } from './rows.ts';
import { ANSWER, BOX, CURSOR, LINES } from './things.ts';
import { TOPICS } from './words.ts';

/** Seconds: a letter typed, the last letters of the first answer, a whole answer, and the wait on its full stop. */
const TYPED = 0.026;
const ENDING = 0.45;
const ANSWERING = 1.35;
const BREATH = 0.62;
/** How much of the first answer is there as the page opens. */
const WRITTEN = 0.8;
/** Seconds the letters are out without a touch, and with one. */
const OUT = 11;
const LED = 7;
/** Seconds the creature is there before it is seen, more than the first answer takes to let go. */
const AHEAD = 1.3;
/** Seconds until all of its lines have left the bubble, and until it is the size of its note. */
const LEAVING = 1.75;
const TUCKED = 2.3;
/** Seconds from the call until every letter is back, and what the page rests then. */
const BACK = 2.5;
const REST = 0.7;
/** Seconds from the call until a question that waits is typed. */
const NEXT = 0.65;

/** When a letter that was always there was written. */
const always = (_k: number) => -1;

/** Who says what, and when: a question is asked, answered, and its answer goes and comes back. */
export function createStory(chat: Chat, opening: number, begin: (topic: number) => void) {
  let topic = opening;
  let now = 0;
  let freed = NEVER;
  let called = NEVER;
  let born = always;
  /** What to do next, in order. */
  let plan: { at: number; run: () => void }[] = [];
  let length = { characters: 0, letters: 0, phrase: [0, 0, 0] };
  let composed = false;
  /** When the last touch was. */
  let touched = -NEVER;
  let waiting: number | undefined;
  /** The question in the last bubble, and what is being typed: from when, for how long, how wide. */
  let asked = opening;
  let typing = { from: NEVER, long: 1, width: 0 };
  /** The question on its way: being typed, or sent and not answered yet. */
  let coming: number | undefined;

  const later = (at: number, run: () => void) => {
    plan.push({ at, run });
  };

  /** Writes the answer from `from` until `to`, a word at a time, the first `there` of it at once. */
  const answer = (from: number, to: number, there: number) => {
    const { answer: string } = TOPICS[topic]!;
    const words: number[] = [];
    let word = 0;
    for (const character of string) {
      words.push(word);
      if (character === ' ') word++;
    }
    const first = word * there;
    born = (k) => {
      const part = (words[k]! - first) / Math.max(word - first, 1);
      if (part < 0) return -1;
      return k === string.length - 1 ? to + 0.06 : from + (to - from) * part;
    };
    length = chat.setAnswer(topic, born);
    if (there === 0) chat.open();
    freed = to + BREATH;
    called = NEVER;
    composed = false;
    begin(topic);
  };

  const ask = (next: number) => {
    const { question } = TOPICS[next]!;
    plan = [];
    waiting = undefined;
    coming = next;
    // An answer cut short stays in its lines
    if (now < freed) freed = NEVER;
    const start = now + 0.35;
    const sent = start + question.length * TYPED + 0.28;
    later(now, () => {
      const width = chat.write(question, start, TYPED);
      typing = { from: start, long: question.length * TYPED, width };
    });
    later(sent, () => {
      typing.from = NEVER;
      asked = next;
      chat.scroll();
      chat.send(question);
    });
    later(sent + 0.42, () => {
      topic = next;
      coming = undefined;
      answer(now + 0.25, now + 0.25 + ANSWERING, 0);
    });
  };

  const call = () => {
    if (now > freed + 1.4 && called === NEVER) called = now;
  };

  return {
    get topic() {
      return topic;
    },
    /** The topic of the last question sent. */
    get asked() {
      return asked;
    },
    get freed() {
      return freed;
    },
    get called() {
      return called;
    },
    get length() {
      return length;
    },
    /** Whether the answer is out of its bubble. */
    get out() {
      return now > freed && now < called;
    },
    /** How present the creature is, from 0 to 1. */
    get present() {
      const rise = Math.min(1, Math.max(0, (now - freed - 1) / 1.7));
      const fall = Math.min(1, Math.max(0, (now - called) / 0.8));
      return rise * (1 - fall);
    },
    call,
    touch() {
      touched = now;
    },
    /** Whether the creature is there, or about to be. */
    get near() {
      return now > freed - AHEAD && now < called + 1.3;
    },
    /** Asks question `next` once the answer is back in its bubble. */
    ask(next: number) {
      touched = now;
      if (next !== coming) waiting = next;
    },

    /** Lays the letters out again after a resize. */
    refit(first: boolean) {
      if (first) answer(0.02, ENDING, WRITTEN);
      else length = chat.setAnswer(topic, born);
      if (coming === undefined) return;
      // What was being typed was laid out for the old size
      if (asked === coming) chat.hide();
      else {
        const next = waiting;
        ask(coming);
        waiting = next;
      }
    },

    /** Moves on to `seconds`. Returns whether the answer lets go in this frame. */
    update(seconds: number) {
      now = seconds;
      const due = plan.filter((step) => step.at <= now);
      plan = plan.filter((step) => step.at > now);
      for (const step of due) step.run();

      const cursor = chat.things[CURSOR]!;
      const box = chat.things[BOX]!;
      const typed = Math.min(1, Math.max(0, (now - typing.from) / typing.long)) * typing.width;
      const x =
        box.goal[0] - box.half[0] + 28 * chat.unit + typed + (typed > 0 ? 3 * chat.unit : 0);
      cursor.goal = [x, box.goal[1]];
      cursor.haste = 40;
      const left = Math.min(1, Math.max(0, (now - freed - 0.25) / LEAVING)) * LINES;
      const small = now > freed + TUCKED ? 1 : left;
      chat.things[ANSWER]!.tuck = now > freed && now < called ? small : 0;
      if (plan.length > 0) return false;
      if (waiting !== undefined && now >= freed) call();

      const idle = now - touched > LED;
      if (now > freed + OUT && idle) call();
      if (waiting !== undefined && (now < freed || now > called + NEXT)) ask(waiting);
      else if (now > called + BACK + REST) ask((topic + 1) % TOPICS.length);

      if (composed || now < freed) return false;
      composed = true;
      return true;
    },
  };
}
