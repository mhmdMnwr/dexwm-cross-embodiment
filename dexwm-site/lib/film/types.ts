/** Shape of public/film/film.json (dexwm_repro/scripts/site/build_film_data.py). */
import type { Body } from "../types";

export interface FilmHand {
  bodies: Body[];
  /** the 50 points the model uses: [body, x, y, z] in the body frame */
  points: number[][];
  /** surface grains for the dissolve: [body, x, y, z, nearest training point] */
  dust: number[][];
  /** palm centre and hand frame (columns: thumb side, back of hand, finger direction) at rest, root frame */
  palm: number[];
  frame: number[][];
  length: number;
  dof: number;
}

export interface FilmCycle {
  start: number;
  end: number;
  /** final box poses predicted by the model for 40 candidate pushes, and their costs */
  cands: number[][];
  costs: number[];
  best: number[];
  best_cost: number;
  real_cost: number;
}

export interface FilmRun {
  hand: string;
  links: string[];
  frames: { links: number[][]; box: number[]; pred: number[] }[];
  cycles: FilmCycle[];
  goal: number[];
  half: number[];
}

export interface FilmData {
  hands: { ability: FilmHand; xhand: FilmHand };
  allegro: FilmHand;
  canon: number[];
  half: number[];
  loss: number[];
  /** recorded training pushes as points, mm: hand 50x3 and box 100x3 per frame */
  train: { ability: { hand: number[][]; box: number[][] }[]; xhand: { hand: number[][]; box: number[][] }[] };
  runs: { ability: FilmRun; allegro: FilmRun };
}
