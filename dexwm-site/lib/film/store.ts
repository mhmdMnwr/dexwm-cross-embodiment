import { SCENES, TOTAL } from "./engine";

/** Story seconds that play by themselves when the page opens (the two hands arriving). */
export const INTRO: number = SCENES[0].dur;
/** Real seconds the opening takes. */
export const INTRO_SECONDS = 4.4;
/** Scroll length of one story second, in viewport heights. */
export const VH_PER_SECOND = 0.36;

/**
 * Shared by the scroll handler and the render loop.
 * target: story time under the current scroll position; t: the same, eased; intro: 0..1 progress of the opening.
 */
export const story = { t: INTRO, target: INTRO, intro: 0, introDone: false, reduced: false };

export const clampT = (t: number) => Math.min(TOTAL, Math.max(INTRO, t));
/** What is on screen: the opening plays by itself; everything after it follows the scroll. */
export const shownTime = () => INTRO * story.intro + (story.t - INTRO);
