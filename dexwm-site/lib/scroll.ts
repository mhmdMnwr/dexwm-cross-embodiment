import { clamp, ss } from "./math";

/**
 * Story position shared by the DOM and the 3D scene.
 * Section i is centred in the viewport at progress i; `smooth` is the damped value the scene renders.
 */
export const story = {
  exact: 0,
  smooth: 0,
  anchors: [0] as number[],
  last: 0,
  reduce: false,
};

/** Chapter i owns progress [i - 0.5, i + 0.5]; neighbours blend across a short seam. */
export const SEAM = 0.09;
export const enter = (P: number, i: number) => ss(i - 0.5 - SEAM, i - 0.5 + SEAM, P);
export const local = (P: number, i: number) => clamp((P - (i - 0.5 + SEAM)) / (1 - 2 * SEAM));

export function measureAnchors(sections: HTMLElement[]) {
  const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  const a = sections.map((el, i) => {
    if (i === 0) return 0;
    if (i === sections.length - 1) return max;
    const top = el.getBoundingClientRect().top + window.scrollY;
    return clamp(top + el.offsetHeight / 2 - window.innerHeight / 2, 0, max);
  });
  for (let i = 1; i < a.length; i++) a[i] = Math.max(a[i], a[i - 1] + 1);
  story.anchors = a;
  story.last = sections.length - 1;
}

export function progressAt(y: number) {
  const a = story.anchors;
  if (a.length < 2) return 0;
  const max = a[a.length - 1];
  y = clamp(y, 0, max);
  for (let i = 0; i < a.length - 1; i++) {
    if (y <= a[i + 1]) return i + clamp((y - a[i]) / Math.max(1, a[i + 1] - a[i]));
  }
  return a.length - 1;
}

export function scrollToSection(i: number) {
  const a = story.anchors;
  const k = Math.round(clamp(i, 0, a.length - 1));
  window.scrollTo({ top: a[k], behavior: story.reduce ? "auto" : "smooth" });
}
