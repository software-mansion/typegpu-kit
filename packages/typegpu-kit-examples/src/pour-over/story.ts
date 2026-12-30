import { d } from 'typegpu';

// What the brew on the CPU and the water on the GPU both know of the story

/** Where the boat and the house stand on a fresh bed, x and z, and which way each points. */
export const HOME = {
  boat: d.vec3f(-0.28, 0.3, -1.02),
  house: d.vec3f(0.34, -0.42, -0.34),
};

/** Seconds of the stream that carry his house off, or blame a player who aimed at it. */
export const LOST = 0.13;
