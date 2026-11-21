"use client";

import raw from "@/data/story.json";
import { reg } from "@/lib/dom";
import type { StoryData } from "@/lib/types";

const H = (raw as unknown as StoryData).numbers.history;
const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const pow = (e: number) => `10${e < 0 ? "⁻" : ""}${String(Math.abs(e)).replace(/\d/g, (c) => SUP[Number(c)])}`;

/** Figure 1: validation and training error per epoch, with the still-box baseline. */
export default function LossChart() {
  const W = 520, Ht = 210, l = 46, r = 10, t = 10, b = 30, n = H.epoch.length;
  const X = (e: number) => l + ((e - 1) / (n - 1)) * (W - l - r);
  const Y = (v: number) => t + ((-3 - Math.log10(v)) / 3) * (Ht - t - b);
  const path = (vals: number[]) => "M" + vals.map((v, i) => `${X(i + 1).toFixed(1)},${Y(v).toFixed(1)}`).join("L");
  const best = H.best_epoch, bv = H.val[best - 1];
  return (
    <figure className="figure">
      <svg
        ref={reg("chart")}
        className="chart"
        viewBox={`0 0 ${W} ${Ht}`}
        role="img"
        aria-labelledby="fig-loss"
        data-l={X(1).toFixed(2)}
        data-r={X(n).toFixed(2)}
        data-t={Y(1e-3).toFixed(2)}
        data-b={Y(1e-6).toFixed(2)}
      >
        {[-6, -5, -4, -3].map((k) => (
          <g key={k}>
            <line className="grid" x1={l} x2={W - r} y1={Y(10 ** k)} y2={Y(10 ** k)} />
            <text x={l - 8} y={Y(10 ** k) + 4} textAnchor="end">{pow(k)}</text>
          </g>
        ))}
        {[1, 20, 40, 60, 80].map((e) => (
          <text key={e} x={X(e)} y={Ht - b + 17} textAnchor="middle">{e}</text>
        ))}
        <text x={W - r} y={Ht - 2} textAnchor="end">epoch</text>
        <line className="baseline" x1={l} x2={W - r} y1={Y(H.static)} y2={Y(H.static)} />
        <text className="label" x={W - r} y={Y(H.static) - 7} textAnchor="end">Still-box baseline</text>
        <path className="train" d={path(H.train)} />
        <path className="val" d={path(H.val)} />
        <text className="label" x={X(66)} y={Y(Math.max(...H.val.slice(58, 74))) - 9} textAnchor="middle">Validation</text>
        <text x={X(66)} y={Y(Math.min(...H.train.slice(58, 74))) + 18} textAnchor="middle">Training</text>
        <circle className="best" cx={X(best)} cy={Y(bv)} r={4.5} />
        <line ref={reg("ph-line")} className="playhead" x1={X(1)} x2={X(1)} y1={t} y2={Ht - b} />
        <circle ref={reg("ph-dot")} className="playhead-dot" cx={X(1)} cy={Y(H.val[0])} r={4} />
      </svg>
      <figcaption id="fig-loss">
        Figure 1. Mean squared error per epoch on a log scale. The ring marks the selected checkpoint (epoch {best}),
        {" "}{Math.round(H.static / bv)}× below the still-box baseline.
      </figcaption>
    </figure>
  );
}
