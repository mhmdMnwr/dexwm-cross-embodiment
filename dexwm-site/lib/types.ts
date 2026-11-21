/** Shape of data/story.json, produced by dexwm_repro/scripts/site/build_site_data.py. */

/** [x, y, z, qx, qy, qz, qw] scaled by 1e4, in the simulator frame (z up, metres). */
export type Pose7 = number[];

export interface Geom {
  mesh: string;
  pos: number[];
  /** MuJoCo order: w, x, y, z */
  quat: number[];
  mat: string;
}

export interface Joint {
  name: string;
  axis: number[];
  range: [number, number];
  /** 0 index, 1 middle, 2 ring, 3 little, 4 thumb, -1 none */
  finger: number;
  q0: number;
  k: number;
}

export interface Body {
  name: string;
  parent: number;
  pos: number[];
  /** MuJoCo order: w, x, y, z */
  quat: number[];
  geoms: Geom[];
  joint?: Joint;
}

/** Per frame: palm pose (Pose7) followed by 5 finger closures scaled by 100. */
export type HandFrame = number[];

export interface HandData {
  experimentHand: "ability_hand" | "xhand";
  scale: number;
  align: { pos: number[]; quat: number[] };
  hero: { pos: number[]; quat: number[] };
  bodies: Body[];
  /** [body index, x, y, z] in the body frame */
  points: number[][];
  joints: number;
  /** shift: [x, y, z] * 1e4, puts the stand-in hand in contact with the box at the run's first push */
  train: { seq: HandFrame[]; shift: number[]; box: Pose7[]; contact: number }[];
  fresh: { seq: HandFrame[]; shift: number[]; box: Pose7[]; pred: Pose7[]; gap: number[] };
  mpc: { seq: HandFrame[]; shift: number[]; box: Pose7[]; pred: Pose7[]; goal: Pose7 };
}

export interface History {
  epoch: number[];
  train: number[];
  val: number[];
  static: number;
  best_epoch: number;
}

export interface StoryData {
  hands: { allegro: HandData; shadow: HandData };
  half: number[];
  /** 100 box surface points, x y z scaled by 1e5 */
  canon: number[];
  numbers: {
    history: History;
    perHand: Record<string, { mse: number; static: number; ratio: number }>;
    closedLoop: { hand: string; mode: string; real: number[]; believed: number[]; offset: number[] }[];
    fresh: Record<string, { n: number; moved_cm: number; err_cm: number; err5_cm: number; static5_cm: number }>;
  };
}

export type HandName = "allegro" | "shadow";
