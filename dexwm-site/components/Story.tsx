"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useState } from "react";
import raw from "@/data/story.json";
import { dom, reg } from "@/lib/dom";
import { clamp, ss } from "@/lib/math";
import { measureAnchors, progressAt, scrollToSection, story } from "@/lib/scroll";
import type { StoryData } from "@/lib/types";
import LossChart from "./LossChart";

const SceneCanvas = dynamic(() => import("./SceneCanvas"), { ssr: false });
const D = raw as unknown as StoryData;

/** Section lengths in viewport heights: longer sections give the scene more scroll to play out. */
const SECTIONS = [
  { id: "intro", nav: "", w: 1.2 },
  { id: "embodiment", nav: "Embodiment", w: 1.6 },
  { id: "representation", nav: "Representation", w: 1.8 },
  { id: "dynamics", nav: "Dynamics", w: 1.7 },
  { id: "training", nav: "Training", w: 2.0 },
  { id: "prediction", nav: "Prediction", w: 1.9 },
  { id: "planning", nav: "Planning", w: 2.0 },
  { id: "conclusions", nav: "Conclusions", w: 1.3 },
];
const LAST = SECTIONS.length - 1;
const two = (n: number) => String(n).padStart(2, "0");

const fresh = D.numbers.fresh, per = D.numbers.perHand;
const loop = (hand: string) => D.numbers.closedLoop.find((r) => r.hand === hand && r.mode === "mpc")!;
const cut = (hand: string) => {
  const r = loop(hand).real;
  return Math.round(100 * (1 - r[r.length - 1] / r[0]));
};

function panelOpacity(i: number, P: number) {
  const fadeIn = i === 0 ? 1 : ss(i - 0.5, i - 0.41, P);
  const fadeOut = i === LAST ? 1 : 1 - ss(i + 0.41, i + 0.5, P);
  return fadeIn * fadeOut;
}

export default function Story() {
  const [gl, setGl] = useState<boolean | null>(null);
  const [ready, setReady] = useState(false);
  const onReady = useCallback(() => setReady(true), []);

  useEffect(() => {
    try {
      const c = document.createElement("canvas");
      setGl(!!(c.getContext("webgl2") || c.getContext("webgl")));
    } catch {
      setGl(false);
    }
  }, []);

  useEffect(() => {
    const reduceMQ = window.matchMedia("(prefers-reduced-motion: reduce)");
    story.reduce = reduceMQ.matches;
    const sections = SECTIONS.map((s) => document.getElementById(`s-${s.id}`) as HTMLElement);
    const read = () => { story.exact = progressAt(window.scrollY); };
    const measure = () => { measureAnchors(sections); read(); };
    measure();
    story.smooth = story.exact;
    document.fonts?.ready.then(measure);

    let active = -1, raf = 0, last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      story.smooth = story.reduce ? story.exact : story.smooth + (story.exact - story.smooth) * (1 - Math.exp(-5.2 * dt));
      if (Math.abs(story.smooth - story.exact) < 1e-4) story.smooth = story.exact;
      const P = story.smooth;
      for (let i = 0; i <= LAST; i++) {
        const el = dom[`panel-${i}`] as HTMLElement | null;
        if (!el) continue;
        const o = panelOpacity(i, P);
        el.style.opacity = o.toFixed(3);
        el.style.transform = `translate3d(0, ${((1 - o) * (P < i ? 20 : -20)).toFixed(1)}px, 0)`;
        el.style.visibility = o < 0.01 ? "hidden" : "visible";
      }
      for (let i = 1; i <= LAST; i++) {
        const f = dom[`fill-${i}`] as HTMLElement | null;
        if (f) f.style.transform = `scaleX(${clamp(P - (i - 0.5)).toFixed(3)})`;
      }
      const bar = dom.progress as HTMLElement | null;
      if (bar) bar.style.transform = `scaleX(${(P / LAST).toFixed(4)})`;
      const a = Math.round(clamp(story.exact, 0, LAST));
      if (a !== active) {
        active = a;
        for (let i = 0; i <= LAST; i++) {
          const el = dom[`panel-${i}`] as HTMLElement | null;
          if (el) el.toggleAttribute("inert", i !== a);
          const n = dom[`nav-${i}`] as HTMLElement | null;
          if (n) (i === a ? n.setAttribute("aria-current", "step") : n.removeAttribute("aria-current"));
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);

    const onKey = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      if ((e.target as HTMLElement)?.closest?.("input, textarea, select, [contenteditable]")) return;
      if (e.key === "ArrowRight") { e.preventDefault(); scrollToSection(Math.round(story.exact) + 1); }
      if (e.key === "ArrowLeft") { e.preventDefault(); scrollToSection(Math.round(story.exact) - 1); }
    };
    const onMotion = () => { story.reduce = reduceMQ.matches; };
    window.addEventListener("scroll", read, { passive: true });
    window.addEventListener("resize", measure);
    window.addEventListener("keydown", onKey);
    reduceMQ.addEventListener("change", onMotion);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", read);
      window.removeEventListener("resize", measure);
      window.removeEventListener("keydown", onKey);
      reduceMQ.removeEventListener("change", onMotion);
    };
  }, []);

  return (
    <>
      <div className={`stage${ready ? " is-ready" : ""}`} aria-hidden="true">
        {gl ? <SceneCanvas onReady={onReady} /> : null}
      </div>
      <div className="scrim" aria-hidden="true" />

      <div className="tags" aria-hidden="true">
        <div className="tag" ref={reg("name-allegro")}><strong>Allegro Hand</strong><span>4 fingers</span></div>
        <div className="tag" ref={reg("name-shadow")}><strong>Shadow Hand</strong><span>5 fingers</span></div>
        <div className="tag" ref={reg("dof-allegro")}><strong>16</strong><span>joints</span></div>
        <div className="tag" ref={reg("dof-shadow")}><strong>24</strong><span>joints</span></div>
        <div className="tag" ref={reg("pts-allegro")}><strong>50</strong><span>surface points</span></div>
        <div className="tag" ref={reg("pts-shadow")}><strong>50</strong><span>surface points</span></div>
        <div className="tag tag--small" ref={reg("lane-allegro")}><strong>Allegro Hand</strong><span>Ability Hand run</span></div>
        <div className="tag tag--small" ref={reg("lane-shadow")}><strong>Shadow Hand</strong><span>XHand run</span></div>
      </div>

      <header className="topbar">
        <a className="brand" href="#s-intro" onClick={(e) => { e.preventDefault(); scrollToSection(0); }}>
          DexWM <span>Reproduction study</span>
        </a>
        <a className="paper" href="https://arxiv.org/abs/2511.01177" target="_blank" rel="noopener noreferrer">arXiv 2511.01177</a>
      </header>

      <div className="panels">
        <article className="panel panel--intro" ref={reg("panel-0")} aria-labelledby="h-intro">
          <h1 id="h-intro">Cross-embodiment world models for dexterous hands</h1>
          <p className="lede">
            A small-scale reproduction of <cite>Scaling Cross-Embodiment World Models for Dexterous Manipulation</cite>:
            one learned dynamics model, trained on two different robot hands, predicts how a pushed box moves and is
            then used to plan pushes.
          </p>
          <dl className="meta">
            <div><dt>Simulator</dt><dd>SAPIEN 3</dd></div>
            <div><dt>Model</dt><dd>DPI-Net, 0.3 M parameters</dd></div>
            <div><dt>Data</dt><dd>2 hands × 100 pushes</dd></div>
            <div><dt>Training</dt><dd>80 epochs, NVIDIA T4</dd></div>
          </dl>
          <p className="cue">Scroll, or use the arrow keys, to step through the sections.</p>
        </article>

        <article className="panel" ref={reg("panel-1")} aria-labelledby="h-1">
          <p className="index">01</p>
          <h2 id="h-1">The embodiment problem</h2>
          <p>
            Robot hands differ in shape and in how they move. The Allegro Hand has four fingers and 16 joints; the
            Shadow Hand has five fingers and 24. A dynamics model that takes joint angles as input is tied to the hand
            it was trained on.
          </p>
          <p className="note">
            The experiments used two other hands, the Ability Hand (6 actuated joints) and the XHand (12). In the
            following sections, their recorded palm motion and finger closure drive the Allegro and Shadow models.
          </p>
        </article>

        <article className="panel" ref={reg("panel-2")} aria-labelledby="h-2">
          <p className="index">02</p>
          <h2 id="h-2">A shared representation: points</h2>
          <p>
            Each hand is described by 50 points on its surface and the object by 100. The action is the displacement
            of every hand point over the next control step of 50 ms. These quantities mean the same thing for any
            hand, so data from different hands can train a single model.
          </p>
        </article>

        <article className="panel" ref={reg("panel-3")} aria-labelledby="h-3">
          <p className="index">03</p>
          <h2 id="h-3">Dynamics as message passing</h2>
          <p>
            Points closer than 4 cm are connected. A graph neural network (DPI-Net) passes messages along these edges
            three times, carrying the effect of contact from the fingertips into the box, and predicts one rigid
            transformation of the box per step.
          </p>
          <table className="readout">
            <caption ref={reg("g-pass")}>Building edges (radius 4 cm)</caption>
            <thead><tr><th scope="col">Box points reached</th><th scope="col">Allegro</th><th scope="col">Shadow</th></tr></thead>
            <tbody><tr><th scope="row">Current step</th><td ref={reg("g-allegro")}>0 / 100</td><td ref={reg("g-shadow")}>0 / 100</td></tr></tbody>
          </table>
        </article>

        <article className="panel" ref={reg("panel-4")} aria-labelledby="h-4">
          <p className="index">04</p>
          <h2 id="h-4">Training</h2>
          <p>
            For each hand, the SAPIEN simulator recorded 100 random pushes of 25 steps: a random finger posture, a
            random approach side and a noisy straight-line motion. One model was trained on both hands with 5-step
            rollouts, a mean-squared-error loss and AdamW, for 80 epochs.
          </p>
          <LossChart />
          <table className="readout">
            <tbody>
              <tr><th scope="row">Epoch</th><td ref={reg("e-epoch")}>1 / 80</td></tr>
              <tr><th scope="row">Validation error</th><td ref={reg("e-val")}>–</td></tr>
            </tbody>
          </table>
        </article>

        <article className="panel" ref={reg("panel-5")} aria-labelledby="h-5">
          <p className="index">05</p>
          <h2 id="h-5">Prediction accuracy</h2>
          <p>
            On pushes held out from training, the model predicts the box from the hand motion alone and feeds its own
            predictions back in. The amber box is the prediction; the grey box is the simulated ground truth.
          </p>
          <table className="results">
            <caption>Table 1. Means over {fresh.ability_hand.n} unseen pushes per hand. Still-box baseline in parentheses.</caption>
            <thead><tr><th scope="col" /><th scope="col">Ability Hand</th><th scope="col">XHand</th></tr></thead>
            <tbody>
              <tr><th scope="row">Squared error vs. baseline</th><td>{Math.round(per.ability_hand.ratio)}× lower</td><td>{Math.round(per.xhand.ratio)}× lower</td></tr>
              <tr><th scope="row">Centre error, 5 steps</th><td>{fresh.ability_hand.err5_cm.toFixed(1)} cm ({fresh.ability_hand.static5_cm.toFixed(1)})</td><td>{fresh.xhand.err5_cm.toFixed(1)} cm ({fresh.xhand.static5_cm.toFixed(1)})</td></tr>
              <tr><th scope="row">Centre error, 25 steps</th><td>{fresh.ability_hand.err_cm.toFixed(1)} cm ({fresh.ability_hand.moved_cm.toFixed(1)})</td><td>{fresh.xhand.err_cm.toFixed(1)} cm ({fresh.xhand.moved_cm.toFixed(1)})</td></tr>
            </tbody>
          </table>
          <table className="readout">
            <caption ref={reg("p-step")}>Step 0 of 25</caption>
            <tbody><tr><th scope="row">Prediction error</th><td ref={reg("p-allegro")}>0.0 cm</td><td ref={reg("p-shadow")}>0.0 cm</td></tr></tbody>
          </table>
        </article>

        <article className="panel" ref={reg("panel-6")} aria-labelledby="h-6">
          <p className="index">06</p>
          <h2 id="h-6">Planning with the model</h2>
          <p>
            A sampling-based model-predictive controller chooses the pushes: 300 candidate motions, 5 refinement rounds
            and a 4-step horizon, all evaluated inside the model. It executes 2 steps, observes the box and plans again.
            White outlines mark the goals.
          </p>
          <table className="results">
            <caption>Table 2. Distance to goal (Chamfer + EMD, m) in simulation, after 8 planning cycles.</caption>
            <thead><tr><th scope="col" /><th scope="col">Ability Hand</th><th scope="col">XHand</th></tr></thead>
            <tbody>
              <tr><th scope="row">Start</th><td>{loop("ability_hand").real[0].toFixed(3)}</td><td>{loop("xhand").real[0].toFixed(3)}</td></tr>
              <tr><th scope="row">After 8 cycles</th><td>{loop("ability_hand").real.at(-1)!.toFixed(3)}</td><td>{loop("xhand").real.at(-1)!.toFixed(3)}</td></tr>
              <tr><th scope="row">Reduction</th><td>{cut("ability_hand")}%</td><td>{cut("xhand")}%</td></tr>
            </tbody>
          </table>
          <table className="readout">
            <tbody><tr><th scope="row">Box to goal, now</th><td ref={reg("m-allegro")}>–</td><td ref={reg("m-shadow")}>–</td></tr></tbody>
          </table>
        </article>

        <article className="panel" ref={reg("panel-7")} aria-labelledby="h-7">
          <p className="index">07</p>
          <h2 id="h-7">Conclusions</h2>
          <ul className="findings">
            <li>A single point-based dynamics model learned from two hands with different kinematics.</li>
            <li>Predictions are accurate over short horizons, about 1 cm after 5 steps, and drift over 25 steps without feedback.</li>
            <li>With replanning every 2 steps, the model moved both boxes most of the way to their goals.</li>
            <li>Limits: two hands, one task, simulation only; transfer to an unseen hand was not tested.</li>
          </ul>
          <p className="refs">
            Hand models from MuJoCo Menagerie: Allegro Hand (BSD licence) and Shadow Hand (Apache 2.0). They stand in
            for the Ability Hand and XHand used in the experiments.
          </p>
          <a className="button" href="https://arxiv.org/abs/2511.01177" target="_blank" rel="noopener noreferrer">Read the paper</a>
        </article>
      </div>

      <nav className="timeline" aria-label="Sections">
        <ol>
          {SECTIONS.slice(1).map((s, k) => (
            <li key={s.id}>
              <button type="button" ref={reg(`nav-${k + 1}`)} onClick={() => scrollToSection(k + 1)}>
                <span className="num">{two(k + 1)}</span> {s.nav}
                <i className="fill" ref={reg(`fill-${k + 1}`)} aria-hidden="true" />
              </button>
            </li>
          ))}
        </ol>
      </nav>
      <span className="progress" ref={reg("progress")} aria-hidden="true" />
      {gl && !ready ? <p className="loading" role="status">Loading 3D models</p> : null}
      {gl === false ? <p className="loading" role="status">3D view unavailable in this browser. The text and figures still work.</p> : null}

      <main>
        {SECTIONS.map((s) => (
          <section key={s.id} id={`s-${s.id}`} className="spacer" style={{ height: `${s.w * 100}svh` }} aria-hidden="true" />
        ))}
      </main>
    </>
  );
}
