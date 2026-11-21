/** DOM nodes the render loop writes to directly (labels, live readouts, chart playhead). */
export const dom: Record<string, HTMLElement | SVGElement | null> = {};

export const reg = (key: string) => (el: HTMLElement | SVGElement | null) => {
  dom[key] = el;
};

export function setText(key: string, text: string) {
  const el = dom[key];
  if (el && el.textContent !== text) el.textContent = text;
}

export function setStyle(key: string, prop: string, value: string) {
  const el = dom[key] as HTMLElement | null;
  if (el) el.style.setProperty(prop, value);
}
