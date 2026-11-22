import { SCENES, STARTS, TOTAL } from "./engine";

/** Story seconds that play by themselves when the page opens (the simulator appearing, its caption). */
export const INTRO: number = 4.2;
/** Real seconds the opening takes. */
export const INTRO_SECONDS = 4.2;
/** Scroll length of one story second, in viewport heights. */
export const VH_PER_SECOND = 0.36;

const sceneStart = (id: string) => STARTS[SCENES.findIndex((s) => s.id === id)];
const sceneDur = (id: string) => SCENES.find((s) => s.id === id)!.dur;

/**
 * Stretches of the story that play by themselves: the scroll brings you to them, stops while they play, then takes
 * over again. They take no scroll length (hold: scroll, in story seconds, that waits on their first frame first).
 */
export interface Gate { id: string; at: number; dur: number; hold: number }
export const GATES: Gate[] = [
  // scrolling brings the two fingertips close; the touch, and the lab giving way to empty space, play by themselves
  { id: "touch", at: sceneStart("touch") + 3.2, dur: sceneDur("touch") - 3.2, hold: 0 },
  // after the last result, a little more scroll starts the ending: the hands gather, then the outro film plays
  { id: "outro", at: sceneStart("close"), dur: sceneDur("close"), hold: 0.5 },
];
/** Story second (shown) at which the page cross-fades from the 3D view into the outro film. */
export const FILM_AT = sceneStart("close") + 3.45;

/** Where each gate sits on the scroll: u0 = the story reaches its first frame, u1 = it starts playing. */
export const GATE_SCROLL = (() => {
  let shift = 0;
  return GATES.map((g) => {
    const u0 = g.at - shift, u1 = u0 + g.hold;
    shift += g.dur - g.hold;
    return { u0, u1, shift };
  });
})();
/** Scroll position (in story seconds) at the bottom of the page. */
export const SCROLL_END = TOTAL - GATE_SCROLL[GATE_SCROLL.length - 1].shift;

/** The scroll position that shows story time t, with every gate before t played. */
export function scrollFor(t: number) {
  let shift = 0;
  for (let i = 0; i < GATES.length; i++) {
    const g = GATES[i];
    if (t <= g.at) return t - shift;
    if (t <= g.at + g.dur) return GATE_SCROLL[i].u1;
    shift = GATE_SCROLL[i].shift;
  }
  return t - shift;
}

/**
 * Shared by the scroll handler and the render loop.
 * target: story time under the current scroll position; t: the same, eased; intro: 0..1 progress of the opening.
 */
export const story = { t: INTRO, target: INTRO, intro: 0, introDone: false, reduced: false };

export const clampT = (t: number) => Math.min(TOTAL, Math.max(INTRO, t));
/** What is on screen: the opening plays by itself; everything after it follows the scroll. */
export const shownTime = () => INTRO * story.intro + (story.t - INTRO);
