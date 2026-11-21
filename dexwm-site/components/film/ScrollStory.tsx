"use client";

import dynamic from "next/dynamic";
import { Component, useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { reg } from "@/lib/dom";
import { SCENES, STARTS, TOTAL, sceneIndex } from "@/lib/film/engine";
import { INTRO, VH_PER_SECOND, clampT, story } from "@/lib/film/store";
import type { FilmData } from "@/lib/film/types";
import styles from "./film.module.css";

const FilmCanvas = dynamic(() => import("./FilmCanvas"), { ssr: false });

/** Where each scene ends (after the opening): the stops for the keys and the side dots. */
const STOPS = SCENES.map((s, i) => STARTS[i] + s.dur).slice(1);
const easeInOut = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

/** Can this browser create a WebGL 2 context at all? (Asking first avoids a crash when the GPU is switched off.) */
function webglAvailable() {
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    if (!gl) return false;
    gl.getExtension("WEBGL_lose_context")?.loseContext();   // give the probe context back straight away
    return true;
  } catch {
    return false;
  }
}

/** Catches a failure while the 3D view starts (e.g. "Error creating WebGL context") instead of crashing the page. */
class GLBoundary extends Component<{ onError: () => void; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  componentDidCatch() { this.props.onError(); }
  render() { return this.state.failed ? null : this.props.children; }
}

/**
 * The scroll story. The opening plays by itself; after that the scroll position drives every animation,
 * forwards and backwards. The only words on screen are the names of the hands.
 * Keys: down / right / space / page down = play to the end of the next scene, up / left = back one scene,
 * Home / End, F = full screen. /?t=40 opens at story second 40.
 */
export default function ScrollStory() {
  const [data, setData] = useState<FilmData | null>(null);
  const [ready, setReady] = useState(false);
  const [gpu, setGpu] = useState<"checking" | "ok" | "failed">("checking");
  const [canvasKey, setCanvasKey] = useState(0);
  const restarts = useRef(0);
  const onReady = useCallback(() => setReady(true), []);
  const onFail = useCallback(() => { setReady(false); setGpu("failed"); }, []);
  // a lost context (driver reset, GPU memory pressure) gets a fresh canvas, twice at most
  const onLost = useCallback(() => {
    setReady(false);
    if (restarts.current >= 2) { setGpu("failed"); return; }
    restarts.current += 1;
    window.setTimeout(() => setCanvasKey((k) => k + 1), 1200);
  }, []);
  const track = useRef<HTMLDivElement>(null);
  const dots = useRef<(HTMLButtonElement | null)[]>([]);
  const cue = useRef<HTMLDivElement>(null);
  const top = useRef<HTMLButtonElement>(null);
  const go = useRef<(t: number, maxSecs?: number) => void>(() => {});

  useEffect(() => {
    setGpu(webglAvailable() ? "ok" : "failed");
    fetch("/film/film.json").then((r) => r.json()).then(setData);
  }, []);

  useEffect(() => {
    story.reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (story.reduced) { story.intro = 1; story.introDone = true; }
    if ("scrollRestoration" in history) history.scrollRestoration = "manual";
    const unit = () => window.innerHeight * VH_PER_SECOND;
    const yOf = (t: number) => (clampT(t) - INTRO) * unit();
    const layout = () => { if (track.current) track.current.style.height = `${(TOTAL - INTRO) * unit() + window.innerHeight}px`; };
    let tween: { from: number; to: number; t0: number; dur: number } | null = null;

    /** Scroll to story time t at a watchable pace, so each scene plays out (long jumps are capped at maxSecs). */
    const goTo = (t: number, maxSecs = 12) => {
      const to = yOf(t);
      if (story.reduced) { tween = null; window.scrollTo(0, to); return; }
      const secs = Math.min(maxSecs, Math.max(0.8, Math.abs(clampT(t) - story.target) * 0.38));
      tween = { from: window.scrollY, to, t0: performance.now(), dur: secs * 1000 };
    };
    go.current = goTo;
    /** Jump without easing, also to a moment inside the opening (used by ?t= and for still frames). */
    const jump = (t: number) => {
      layout();
      tween = null;
      story.intro = t < INTRO ? Math.max(0, t / INTRO) : 1;
      story.introDone = true;
      const s = clampT(t);
      window.scrollTo(0, yOf(s));
      story.target = story.t = s;
    };
    layout();
    const at = new URLSearchParams(window.location.search).get("t");
    if (at !== null && isFinite(+at)) jump(+at);
    else window.scrollTo(0, 0);
    (window as unknown as { __story: { jump: (t: number) => void } }).__story = { jump };

    const onScroll = () => { story.target = clampT(INTRO + window.scrollY / unit()); };
    const cancel = () => { tween = null; };
    const onResize = () => { const t = story.target; layout(); window.scrollTo(0, yOf(t)); };
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const cur = tween ? INTRO + tween.to / unit() : story.target;
      const fwd = e.key === "ArrowDown" || e.key === "ArrowRight" || e.key === "PageDown" || (e.key === " " && !e.shiftKey);
      const back = e.key === "ArrowUp" || e.key === "ArrowLeft" || e.key === "PageUp" || (e.key === " " && e.shiftKey);
      if (fwd) { e.preventDefault(); goTo(STOPS.find((s) => s > cur + 0.05) ?? TOTAL); }
      else if (back) { e.preventDefault(); goTo([INTRO, ...STOPS].reverse().find((s) => s < cur - 0.05) ?? INTRO); }
      else if (e.key === "Home") { e.preventDefault(); goTo(INTRO, 4); }
      else if (e.key === "End") { e.preventDefault(); goTo(TOTAL, 4); }
      else if (e.key === "f" || e.key === "F") {
        if (document.fullscreenElement) document.exitFullscreen();
        else document.documentElement.requestFullscreen?.().catch(() => {});
      }
    };

    let raf = 0;
    const tick = (now: number) => {
      if (tween) {
        const k = Math.min(1, (now - tween.t0) / tween.dur);
        window.scrollTo(0, tween.from + (tween.to - tween.from) * easeInOut(k));
        if (k >= 1) tween = null;
      }
      const i = sceneIndex(story.t);
      dots.current.forEach((d, k) => { if (d) d.dataset.state = k + 1 < i ? "past" : k + 1 === i ? "on" : "next"; });
      if (cue.current) cue.current.dataset.on = story.introDone && story.target < INTRO + 0.3 ? "1" : "0";
      if (top.current) top.current.dataset.on = story.target > TOTAL - 0.3 ? "1" : "0";
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("wheel", cancel, { passive: true });
    window.addEventListener("touchstart", cancel, { passive: true });
    window.addEventListener("resize", onResize);
    window.addEventListener("keydown", onKey);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("wheel", cancel);
      window.removeEventListener("touchstart", cancel);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  return (
    <div className={styles.root}>
      <div className={`${styles.stage} ${ready ? styles.ready : ""}`} aria-hidden="true">
        {data && gpu === "ok" ? (
          <GLBoundary key={canvasKey} onError={onFail}>
            <FilmCanvas data={data} onReady={onReady} onLost={onLost} />
          </GLBoundary>
        ) : null}
      </div>
      <div className={styles.name} ref={reg("name-ability")}>Ability Hand</div>
      <div className={styles.name} ref={reg("name-xhand")}>XHand</div>
      <div className={styles.name} ref={reg("name-allegro")}>Allegro Hand</div>
      <div className={styles.fade} ref={reg("fade")} aria-hidden="true" />
      {!ready && gpu !== "failed" ? <div className={styles.loading} role="status" aria-label="Loading" /> : null}
      {gpu === "failed" ? (
        <div className={styles.nogl} role="alert">
          <p className={styles.noglTitle}>The 3D view could not start</p>
          <p>
            This browser has WebGL switched off, usually after its graphics process crashed. Quit the browser completely
            and open it again (in Chrome: go to <code>chrome://restart</code>), then reload this page. If it still fails,
            turn on &ldquo;Use graphics acceleration when available&rdquo; in the browser settings.
          </p>
          <button type="button" onClick={() => window.location.reload()}>Reload</button>
        </div>
      ) : null}

      <nav className={styles.rail} aria-label="Scenes" hidden={gpu === "failed"}>
        {STOPS.map((s, k) => (
          <button key={s} type="button" className={styles.dot} aria-label={`Scene ${k + 1}`}
            ref={(el) => { dots.current[k] = el; }} onClick={() => go.current(s, 5)} />
        ))}
      </nav>
      <div className={styles.cue} ref={cue} aria-hidden="true" hidden={gpu === "failed"}>
        <svg width="22" height="34" viewBox="0 0 22 34" fill="none" stroke="currentColor" strokeWidth="1.4">
          <rect x="1" y="1" width="20" height="32" rx="10" />
          <line className={styles.wheel} x1="11" y1="8" x2="11" y2="13" strokeLinecap="round" />
        </svg>
      </div>
      <button type="button" className={styles.top} ref={top} aria-label="Back to the start" onClick={() => go.current(INTRO, 4)}>
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
          <path d="M2 9 7 4l5 5" />
        </svg>
      </button>
      <div ref={track} className={styles.track} />
    </div>
  );
}
