import type { Pose } from './sleeper.ts';

const makeHand = () => ({
  /** Where it takes the hem, and how strongly, from 0 to 1. */
  target: [0, 0, 0] as [number, number, number],
  grip: 1,
  /** From 0, free, to 1, on the duvet, and which part of it: the hem or Snooze. */
  held: 1,
  on: 'hem' as 'hem' | 'snooze',
  curl: 1,
  slack: 0,
  /** How far it is raised to strike, from 0 to 1, and how much bigger that makes it. */
  raised: 0,
  size: 1,
});

/** What the story shows this frame: the sleeper's pose, face and hands, and what the room does. */
export function createStage() {
  const pose: Pose = {
    x: 0,
    y: 0.34,
    z: -0.1,
    lean: 0.62,
    roll: 0,
    tilt: 0,
    breath: 0,
    knees: 0.75,
    sway: 0,
    hammer: 0,
  };
  const face = {
    gaze: [0, 0] as [number, number],
    lids: [1, 1] as [number, number],
    brow: 0,
    mouth: 0,
    smile: 0,
    pupil: 1,
  };
  const hands = [makeHand(), makeHand()];

  return {
    pose,
    face,
    hands,
    ringing: 0,
    snoozes: 0,
    /** How far each button is pressed, from 0 to 1. */
    pressed: [0, 0] as [number, number],
    /** How brightly Snooze lights up as it is hit, from 0 to 1. */
    lit: 0,
    /** How fast the freed duvet flies off, in metres a second: up and towards the feet. */
    carry: [0, 0] as [number, number],
    /** How hard the sleeper's feet spread the duvet out again, from 0 to 1. */
    spread: 0,
    /** How strongly the sleeper billows the whole duvet back over the bed, from 0 to 1. */
    toss: 0,
    /** How far the billow has run from the hem to the feet, from 0 to 1. */
    wave: 0,
    /** 1 when the billow finds the duvet off the dial, maybe behind it. */
    through: 0,
    /**
     * Where the hem goes beside the hands, how strongly as the sleeper hauls it over, how far its
     * corners hang, and how strongly its middle alone follows the hands in a tug.
     */
    hem: { y: 0, z: 0, grip: 0, drape: 0, tug: 0 },
    /** Whether the freed duvet is flying, whoever holds it. */
    flying: false,
    exposed: false,
    /** Whether the sleeper has torn the duvet from whoever holds it. */
    torn: false,
    /** How far the camera steps back from the flying duvet, and comes close to the caught face, from 0 to 1. */
    back: 0,
    close: 0,
    /** How far it has come to the stare alone, once the time has been read. */
    closer: 0,
    /** How firmly each button is held up by its sides to be read, Snooze and Stop, from 0 to 1. */
    shown: [0, 0] as [number, number],
    /** How hard the wall shakes. */
    shake: 0,
    /** 1 while the left hand is out over the duvet to slap Snooze. */
    slapping: 0,
    /** How fast asleep the sleeper is, from 0 to 1. */
    snores: 0,
  };
}
