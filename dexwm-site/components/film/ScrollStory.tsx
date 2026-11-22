"use client";

import dynamic from "next/dynamic";
import { Component, useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { reg } from "@/lib/dom";
import { SCENES, STARTS, TOTAL, sceneIndex } from "@/lib/film/engine";
import { FILM_AT, GATES, GATE_SCROLL, INTRO, SCROLL_END, VH_PER_SECOND, clampT, scrollFor, shownTime, story } from "@/lib/film/store";
import type { FilmData } from "@/lib/film/types";
import styles from "./film.module.css";

const FilmCanvas = dynamic(() => import("./FilmCanvas"), { ssr: false });

/** Where each scene ends (after the opening): the stops for the keys and the side dots. */
const STOPS = SCENES.map((s, i) => STARTS[i] + s.dur).filter((e) => e > INTRO);
/** The scene each dot stands for. */
const DOT_SCENE = STOPS.map((e) => sceneIndex(e - 0.01));
const easeInOut = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
/** The outro film is rendered this much taller than the page's 30-degree view, so it can be cropped to match any screen. */
const FILM_OVERSCAN = 1.125;
/** How far (story seconds of scroll) you go back above a part that played by itself before it plays again. */
const REARM = 0.5;

type Phase = "before" | "playing" | "after";
interface GateRun { phase: Phase; p: number; frozen: boolean }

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
 * The scroll story. The opening plays by itself; after that the scroll position drives every animation, forwards and
 * backwards, except two parts that play by themselves while the scroll waits: the fingertip touch (scrolling brings
 * the hands close, then the touch plays) and the ending (the hands gather, then the outro film rendered in Blender).
 * The only words on screen are the names of the hands.
 * Keys: down / right / space / page down = play to the end of the next scene, up / left = back one scene,
 * Home / End, F = full screen. /?t=40 opens at story second 40.
 */
export default function ScrollStory() {
  const [data, setData] = useState<FilmData | null>(null);
  const [ready, setReady] = useState(false);
  const [gpu, setGpu] = useState<"checking" | "ok" | "failed">("checking");
  const [canvasKey, setCanvasKey] = useState(0);
  const [paused, setPaused] = useState(false);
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
  const root = useRef<HTMLDivElement>(null);
  const track = useRef<HTMLDivElement>(null);
  const film = useRef<HTMLVideoElement>(null);
  const dots = useRef<(HTMLButtonElement | null)[]>([]);
  const cue = useRef<HTMLDivElement>(null);
  const top = useRef<HTMLButtonElement>(null);
  const go = useRef<(t: number, maxSecs?: number) => void>(() => {});

  useEffect(() => {
    setGpu(webglAvailable() ? "ok" : "failed");
    fetch("/film/film.json").then((r) => r.json()).then(setData);
  }, []);
  // the outro film loads once the 3D view is up, so it never competes with the models
  useEffect(() => { if (ready && film.current && film.current.preload !== "auto") film.current.preload = "auto"; }, [ready]);

  useEffect(() => {
    story.reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (story.reduced) { story.intro = 1; story.introDone = true; }
    if ("scrollRestoration" in history) history.scrollRestoration = "manual";
    const gates: GateRun[] = GATES.map(() => ({ phase: "before", p: 0, frozen: false }));
    const unit = () => window.innerHeight * VH_PER_SECOND;
    /** Scroll position <-> pixels. The scroll position counts story seconds, without the parts that play by themselves. */
    const yOfU = (u: number) => (u - INTRO) * unit();
    const uNow = () => INTRO + window.scrollY / unit();
    let tween: { from: number; to: number; toT: number; t0: number; dur: number } | null = null;
    let lockY: number | null = null;
    let filmOn = false, filmEnded = false, filmOk = true, pauseTimer = 0, lastU = INTRO;

    const layout = () => {
      if (track.current) track.current.style.height = `${(SCROLL_END - INTRO) * unit() + window.innerHeight}px`;
      // the film is framed like the 3D view: same 30-degree height, wider on narrow screens (see engine.ts)
      const v = film.current;
      if (v) {
        const W = window.innerWidth, H = window.innerHeight;
        const fit = Math.min(1.8, Math.max(1, 16 / 9 / (W / H)));
        let h = (H * FILM_OVERSCAN) / fit, w = (h * 16) / 9;
        const k = Math.max(1, W / w, H / h);
        w *= k; h *= k;
        Object.assign(v.style, { width: `${w}px`, height: `${h}px`, left: `${(W - w) / 2}px`, top: `${(H - h) / 2}px` });
      }
    };

    /** The story time for scroll position u, given which parts have played. */
    const targetFor = (u: number) => {
      let shift = 0;
      for (let i = 0; i < GATES.length; i++) {
        const g = GATES[i], s = gates[i], pos = GATE_SCROLL[i];
        if (s.phase === "playing") return g.at + s.p * g.dur;
        if (s.phase === "after") {
          if (u >= pos.u1) { shift = pos.shift; continue; }
          return g.at + g.dur;                     // just above it: it stays played
        }
        return u < pos.u0 ? u + shift : g.at;      // not played yet: the story waits on its first frame
      }
      return u + shift;
    };

    /** Scroll to story time t at a watchable pace, so each scene plays out (long jumps are capped at maxSecs). */
    const goTo = (t: number, maxSecs = 12) => {
      const toT = clampT(t), toU = scrollFor(toT), to = yOfU(toU);
      // a part playing by itself stops: it counts as played when the jump goes past it
      gates.forEach((s, i) => { if (s.phase === "playing") s.phase = toU >= GATE_SCROLL[i].u1 ? "after" : "before"; });
      lockY = null;
      if (story.reduced) { tween = null; window.scrollTo(0, to); return; }
      const secs = Math.min(maxSecs, Math.max(0.8, Math.abs(toT - story.target) * 0.38));
      tween = { from: window.scrollY, to, toT, t0: performance.now(), dur: secs * 1000 };
    };
    go.current = goTo;
    /** Jump without easing, also into the opening or into a part that plays by itself (hold: keep it still, for stills). */
    const jump = (t: number, hold = false) => {
      layout();
      tween = null;
      lockY = null;
      story.intro = t < INTRO ? Math.max(0, t / INTRO) : 1;
      story.introDone = true;
      const s = clampT(t);
      gates.forEach((r, i) => {
        const g = GATES[i];
        if (s >= g.at + g.dur) Object.assign(r, { phase: "after", p: 1, frozen: false });
        else if (s > g.at) Object.assign(r, { phase: "playing", p: (s - g.at) / g.dur, frozen: hold });
        else Object.assign(r, { phase: "before", p: 0, frozen: false });
      });
      window.scrollTo(0, yOfU(scrollFor(s)));
      story.target = story.t = s;
    };
    layout();
    const at = new URLSearchParams(window.location.search).get("t");
    if (at !== null && isFinite(+at)) jump(+at);
    else window.scrollTo(0, 0);
    // for tests and still frames: jump anywhere, and read where the story is
    (window as unknown as { __story: unknown }).__story = {
      jump,
      state: () => ({ t: story.t, target: story.target, y: window.scrollY, lock: lockY, film: filmOn, gates: gates.map((g) => `${g.phase}:${g.p.toFixed(2)}`) }),
    };

    // while a part plays by itself the scroll stays where it is
    const onScroll = () => { if (lockY !== null && Math.abs(window.scrollY - lockY) > 1) window.scrollTo(0, lockY); };
    const onWheel = (e: WheelEvent) => { if (lockY !== null) e.preventDefault(); tween = null; };
    const onTouchMove = (e: TouchEvent) => { if (lockY !== null) e.preventDefault(); };
    const cancel = () => { tween = null; };
    const onResize = () => { layout(); window.scrollTo(0, yOfU(lastU)); if (lockY !== null) lockY = yOfU(lastU); };
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const fwd = e.key === "ArrowDown" || e.key === "ArrowRight" || e.key === "PageDown" || (e.key === " " && !e.shiftKey);
      const back = e.key === "ArrowUp" || e.key === "ArrowLeft" || e.key === "PageUp" || (e.key === " " && e.shiftKey);
      const playing = gates.some((s) => s.phase === "playing");
      const cur = tween ? tween.toT : story.target;
      if (fwd) { e.preventDefault(); if (!playing) goTo(STOPS.find((s) => s > cur + 0.05) ?? TOTAL); }
      else if (back) { e.preventDefault(); goTo([INTRO, ...STOPS].reverse().find((s) => s < cur - 0.05) ?? INTRO); }
      else if (e.key === "Home") { e.preventDefault(); goTo(INTRO, 4); }
      else if (e.key === "End") { e.preventDefault(); goTo(TOTAL, 4); }
      else if (e.key === "f" || e.key === "F") {
        if (document.fullscreenElement) document.exitFullscreen();
        else document.documentElement.requestFullscreen?.().catch(() => {});
      }
    };
    const v = film.current;
    const onEnded = () => { filmEnded = true; };
    const onFilmError = () => { filmOk = false; };
    v?.addEventListener("ended", onEnded);
    v?.addEventListener("error", onFilmError);
    v?.querySelectorAll("source").forEach((s) => s.addEventListener("error", () => { if (v.networkState === v.NETWORK_NO_SOURCE) filmOk = false; }));

    let raf = 0, last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.1, Math.max(0, (now - last) / 1000));
      last = now;
      if (tween) {
        const k = Math.min(1, (now - tween.t0) / tween.dur);
        window.scrollTo(0, tween.from + (tween.to - tween.from) * easeInOut(k));
        if (k >= 1) tween = null;
      }
      // the parts that play by themselves: start when the scroll reaches them, skip them when a jump passes over them
      const u = uNow();
      lastU = u;
      // (a part with a run-up re-arms halfway up it, so the stop just before it shows the story before it)
      gates.forEach((s, i) => { if (s.phase === "after" && u < GATE_SCROLL[i].u1 - (GATES[i].hold > 0 ? GATES[i].hold / 2 : REARM)) s.phase = "before"; });
      const i = gates.findIndex((s) => s.phase !== "after");
      lockY = null;
      if (i >= 0) {
        const s = gates[i], u1 = GATE_SCROLL[i].u1;
        if (s.phase === "before" && u >= u1 - 3 / unit()) {          // (scroll positions are whole pixels)
          if (tween && Math.abs(tween.to - yOfU(u1)) > 2) s.phase = "after";
          else Object.assign(s, { phase: "playing", p: 0, frozen: false });
        }
        if (s.phase === "playing") {
          if (!s.frozen) s.p = Math.min(1, s.p + dt / GATES[i].dur);
          if (s.p >= 1) s.phase = "after";
          else lockY = yOfU(u1);
        }
      }
      if (lockY !== null && Math.abs(window.scrollY - lockY) > 1) window.scrollTo(0, lockY);
      story.target = clampT(targetFor(u));

      // the outro film takes over from the 3D view once the hands have gathered
      const outro = gates[gates.length - 1];
      const want = filmOk && !!film.current && outro.phase !== "before" && shownTime() >= FILM_AT;
      if (want !== filmOn) {
        filmOn = want;
        const f = film.current!;
        if (root.current) root.current.dataset.outro = want ? "1" : "0";
        window.clearTimeout(pauseTimer);
        if (want) {
          filmEnded = false;
          f.currentTime = 0;
          f.play().catch(() => { filmOk = false; });
          pauseTimer = window.setTimeout(() => setPaused(true), 900);   // nothing to draw under the film
        } else {
          f.pause();
          setPaused(false);
        }
      }

      const n = sceneIndex(story.t);
      dots.current.forEach((d, k) => { if (d) d.dataset.state = DOT_SCENE[k] < n ? "past" : DOT_SCENE[k] === n ? "on" : "next"; });
      if (cue.current) cue.current.dataset.on = story.introDone && story.target < INTRO + 0.3 ? "1" : "0";
      if (top.current) top.current.dataset.on = (filmOn ? filmEnded : story.target > TOTAL - 0.3) ? "1" : "0";
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("wheel", onWheel, { passive: false });
    window.addEventListener("touchmove", onTouchMove, { passive: false });
    window.addEventListener("touchstart", cancel, { passive: true });
    window.addEventListener("resize", onResize);
    window.addEventListener("keydown", onKey);
    return () => {
      cancelAnimationFrame(raf);
      window.clearTimeout(pauseTimer);
      v?.removeEventListener("ended", onEnded);
      v?.removeEventListener("error", onFilmError);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("wheel", onWheel);
      window.removeEventListener("touchmove", onTouchMove);
      window.removeEventListener("touchstart", cancel);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  return (
    <div className={styles.root} ref={root}>
      <div className={`${styles.stage} ${ready ? styles.ready : ""}`} aria-hidden="true">
        {data && gpu === "ok" ? (
          <GLBoundary key={canvasKey} onError={onFail}>
            <FilmCanvas data={data} onReady={onReady} onLost={onLost} paused={paused} />
          </GLBoundary>
        ) : null}
      </div>
      {/* the ending, rendered in Blender (dexwm_repro/scripts/blender/outro.py); it starts on the 3D view's last frame */}
      <video className={styles.film} ref={film} muted playsInline preload="none" poster="/film/outro_poster.webp" aria-hidden="true" tabIndex={-1}>
        <source src="/film/outro.webm" type="video/webm" />
        <source src="/film/outro.mp4" type="video/mp4" />
      </video>
      <div className={styles.filmShade} aria-hidden="true" />
      {/* the intro's two captions: the only words besides the names of the hands */}
      <div className={styles.cap} ref={reg("cap-0")}>
        <p className={styles.capTitle}>SAPIEN physics simulator</p>
        <p className={styles.capSub}>a robot hand, a box and a table, with real contact and friction</p>
      </div>
      <div className={styles.cap} ref={reg("cap-1")}>
        <p className={styles.capTitle}>The task: push the box onto its goal</p>
        <p className={styles.capSub}>no grasping, only pushing: the hand must predict how the box will slide and turn</p>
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
