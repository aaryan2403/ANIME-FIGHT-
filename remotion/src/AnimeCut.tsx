import { Audio, Video } from "@remotion/media";
import { linearTiming, TransitionSeries } from "@remotion/transitions";
import { fade } from "@remotion/transitions/fade";
import { slide } from "@remotion/transitions/slide";
import React from "react";
import { AbsoluteFill, interpolate, random, Sequence, staticFile, useCurrentFrame, useVideoConfig } from "remotion";

export type Shot = {
  src: string;
  durationInFrames: number;
  playbackRate: number;
  transition: "cut" | "flash" | "whip" | "fade" | string;
  transitionFrames: number;
  move: string;
  fx: string[];
  impacts: number[]; // frames relative to the shot start (detected motion peaks)
  strong?: number[]; // the strongest peaks: these get the full white-flash + inverted impact frame
  intensity: number;
};

export type Cue = { src: string; from: number; volume: number };

export type CutProps = {
  fps: number;
  width: number;
  height: number;
  durationInFrames: number;
  shots: Shot[];
  sfx: Cue[];
  dialogue: Cue[];
  ambience: { src: string; volume: number } | null;
};

const since = (frame: number, events: number[]) => {
  let best = Infinity;
  for (const e of events) if (frame >= e) best = Math.min(best, frame - e);
  return best;
};

// Subtle virtual camera on top of the AI camera motion (the generated footage already moves).
const camera = (move: string, t: number) => {
  switch (move) {
    case "push_in":
      return { s: interpolate(t, [0, 1], [1.02, 1.1]), x: 0, y: 0, r: 0 };
    case "pull_out":
      return { s: interpolate(t, [0, 1], [1.1, 1.02]), x: 0, y: 0, r: 0 };
    case "pan_left":
      return { s: 1.08, x: interpolate(t, [0, 1], [30, -30]), y: 0, r: 0 };
    case "pan_right":
      return { s: 1.08, x: interpolate(t, [0, 1], [-30, 30]), y: 0, r: 0 };
    case "orbit":
      return { s: 1.08, x: interpolate(t, [0, 1], [-20, 20]), y: 0, r: interpolate(t, [0, 1], [-1.2, 1.2]) };
    case "crane_up":
      return { s: interpolate(t, [0, 1], [1.1, 1.03]), x: 0, y: interpolate(t, [0, 1], [-24, 18]), r: 0 };
    default:
      return { s: 1.06, x: 0, y: 0, r: 0 };
  }
};

const SpeedLines: React.FC<{ seed: string; strength: number }> = ({ seed, strength }) => {
  const { width, height } = useVideoConfig();
  const frame = useCurrentFrame();
  if (strength <= 0.01) return null;
  const k = Math.floor(frame / 2);
  const cx = width / 2;
  const cy = height / 2;
  return (
    <svg width={width} height={height} style={{ position: "absolute", opacity: 0.5 * strength, mixBlendMode: "screen" }}>
      {Array.from({ length: 110 }, (_, i) => {
        const a = random(`${seed}-a-${i}-${k}`) * Math.PI * 2;
        const r0 = height * (0.25 + random(`${seed}-r-${i}-${k}`) * 0.3);
        const r1 = Math.max(width, height);
        return (
          <line key={i} x1={cx + Math.cos(a) * r0} y1={cy + Math.sin(a) * r0} x2={cx + Math.cos(a) * r1} y2={cy + Math.sin(a) * r1}
            stroke="white" strokeWidth={1 + random(`${seed}-w-${i}`) * 6} strokeLinecap="round" />
        );
      })}
    </svg>
  );
};

const Particles: React.FC<{ seed: string; bursts: number[]; ambient: boolean; debris: boolean }> = ({ seed, bursts, ambient, debris }) => {
  const frame = useCurrentFrame();
  const { width, height, fps } = useVideoConfig();
  const sp = 24 / fps; // speeds are tuned for 24 fps
  const out: React.ReactNode[] = [];
  if (ambient) {
    for (let i = 0; i < 46; i++) {
      const x = (random(`${seed}-dx-${i}`) * width + frame * sp * (1.5 + random(`${seed}-dv-${i}`) * 3)) % width;
      const y = height * (0.55 + random(`${seed}-dy-${i}`) * 0.45) - frame * sp * 0.4;
      const s = (3 + random(`${seed}-ds-${i}`) * 9) * (width / 1280);
      out.push(<div key={`a${i}`} style={{ position: "absolute", left: x, top: y, width: s, height: s, borderRadius: "50%",
        background: "rgba(214,190,150,0.45)", filter: "blur(1.5px)" }} />);
    }
  }
  bursts.forEach((b, bi) => {
    const age = (frame - b) * sp;
    if (age < 0 || age > 30) return;
    for (let i = 0; i < 28; i++) {
      const dir = random(`${seed}-b${bi}-${i}`) * Math.PI - Math.PI;
      const speed = (6 + random(`${seed}-bs${bi}-${i}`) * 14) * (width / 1280);
      const x = width / 2 + (random(`${seed}-bx${bi}-${i}`) - 0.5) * width * 0.25 + Math.cos(dir) * speed * age;
      const y = height * 0.8 + Math.sin(dir) * speed * age * 0.5;
      const s = (20 + age * (3 + random(`${seed}-bz${bi}-${i}`) * 4)) * (width / 1280);
      const o = interpolate(age, [0, 4, 30], [0, 0.55, 0], { extrapolateRight: "clamp" });
      out.push(<div key={`b${bi}-${i}`} style={{ position: "absolute", left: x - s / 2, top: y - s / 2, width: s, height: s,
        borderRadius: "50%", opacity: o, background: "radial-gradient(circle, rgba(200,175,135,0.9) 0%, rgba(160,135,100,0) 70%)" }} />);
    }
    if (debris) {
      for (let i = 0; i < 18; i++) {
        const vx = (random(`${seed}-rx${bi}-${i}`) - 0.5) * 30 * (width / 1280);
        const vy = -(8 + random(`${seed}-ry${bi}-${i}`) * 16) * (width / 1280);
        const x = width / 2 + vx * age;
        const y = height * 0.78 + vy * age + 0.9 * age * age * (width / 1280);
        const s = (4 + random(`${seed}-rs${bi}-${i}`) * 9) * (width / 1280);
        out.push(<div key={`r${bi}-${i}`} style={{ position: "absolute", left: x, top: y, width: s, height: s * 0.7,
          background: "#4a3d30", transform: `rotate(${age * 40 * random(`${seed}-rr${bi}-${i}`)}deg)`,
          opacity: interpolate(age, [0, 24, 30], [1, 1, 0], { extrapolateRight: "clamp" }) }} />);
      }
    }
  });
  return <AbsoluteFill style={{ pointerEvents: "none" }}>{out}</AbsoluteFill>;
};

const bolt = (seed: string, x0: number, y0: number, x1: number, y1: number, depth: number) => {
  let pts: [number, number][] = [[x0, y0], [x1, y1]];
  let disp = Math.hypot(x1 - x0, y1 - y0) / 4;
  for (let d = 0; d < depth; d++) {
    const next: [number, number][] = [];
    for (let i = 0; i < pts.length - 1; i++) {
      const [ax, ay] = pts[i];
      const [bx, by] = pts[i + 1];
      next.push([ax, ay], [(ax + bx) / 2 + (random(`${seed}-${d}-${i}-x`) - 0.5) * disp, (ay + by) / 2 + (random(`${seed}-${d}-${i}-y`) - 0.5) * disp]);
    }
    next.push(pts[pts.length - 1]);
    pts = next;
    disp /= 2;
  }
  return pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
};

const Lightning: React.FC<{ seed: string; events: number[] }> = ({ seed, events }) => {
  const frame = useCurrentFrame();
  const { width, height, fps } = useVideoConfig();
  const age = since(frame, events) * (24 / fps);
  if (age > 10) return null;
  const k = Math.floor(frame / Math.max(1, fps / 12));
  const opacity = interpolate(age, [0, 10], [1, 0]) * (random(`${seed}-f-${k}`) > 0.3 ? 1 : 0.25);
  const cx = width / 2;
  const cy = height * 0.55;
  return (
    <svg width={width} height={height} style={{ position: "absolute", opacity, mixBlendMode: "screen" }}>
      <defs>
        <filter id={`g-${seed}`}><feGaussianBlur stdDeviation="7" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
      </defs>
      {Array.from({ length: 6 }, (_, i) => {
        const a = random(`${seed}-ba-${i}-${k}`) * Math.PI * 2;
        const len = height * (0.35 + random(`${seed}-bl-${i}`) * 0.5);
        const d = bolt(`${seed}-${i}-${k}`, cx, cy, cx + Math.cos(a) * len, cy + Math.sin(a) * len * 0.7, 5);
        return (
          <g key={i} filter={`url(#g-${seed})`}>
            <path d={d} stroke="rgba(150,200,255,0.9)" strokeWidth={10} fill="none" />
            <path d={d} stroke="white" strokeWidth={3} fill="none" />
          </g>
        );
      })}
    </svg>
  );
};

const Shockwave: React.FC<{ events: number[] }> = ({ events }) => {
  const frame = useCurrentFrame();
  const { width, height, fps } = useVideoConfig();
  const age = since(frame, events) * (24 / fps);
  if (age > 14) return null;
  const r = interpolate(age, [0, 14], [0.05, 1.1]) * Math.max(width, height);
  return (
    <AbsoluteFill style={{ justifyContent: "center", alignItems: "center", pointerEvents: "none" }}>
      <div style={{ width: r, height: r * 0.55, borderRadius: "50%", border: `${Math.max(4, 30 - age * 2)}px solid rgba(255,255,255,0.75)`,
        boxShadow: "0 0 40px rgba(180,220,255,0.8)", opacity: interpolate(age, [0, 14], [1, 0]) }} />
    </AbsoluteFill>
  );
};

const ShotLayer: React.FC<{ shot: Shot; index: number }> = ({ shot, index }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const seed = `s${index}`;
  const t = frame / Math.max(1, shot.durationInFrames - 1);
  const cam = camera(shot.move, t);
  const hits = shot.fx.includes("impact") || shot.impacts.length > 0 ? shot.impacts : [];
  const sinceHit = since(frame, hits) * (24 / fps);
  const sinceBig = since(frame, hits.length ? (shot.strong ?? hits.slice(0, 1)) : []) * (24 / fps);
  const shakeAmp = (sinceHit < 12 ? interpolate(sinceHit, [0, 12], [10 + 8 * shot.intensity, 0]) : 0) + (shot.move === "shake" ? 4 : 0);
  const sx = (random(`${seed}-sx-${frame}`) - 0.5) * 2 * shakeAmp;
  const sy = (random(`${seed}-sy-${frame}`) - 0.5) * 2 * shakeAmp;
  // anime impact frame: white flash, 2 inverted high-contrast frames, then a punchy settle
  let filter = "saturate(1.06) contrast(1.04)";
  let flash = 0;
  if (sinceBig < 1) flash = 0.7;
  else if (sinceBig <= 2) filter = "invert(1) grayscale(1) contrast(3.2)";
  else if (sinceHit <= 3) filter = "contrast(1.5) saturate(1.4) brightness(1.12)";
  const speed = shot.fx.includes("speedlines") ? (sinceHit < 10 ? interpolate(sinceHit, [0, 10], [1, 0.25]) : 0.2) : 0;
  // flash-cut transition: white pop on the first frames of the shot
  const cutFlash = shot.transition === "flash" ? interpolate(frame, [0, 3 * (fps / 24)], [1, 0], { extrapolateRight: "clamp" }) : 0;
  return (
    <AbsoluteFill style={{ backgroundColor: "black", overflow: "hidden" }}>
      <AbsoluteFill style={{ transform: `translate(${cam.x + sx}px, ${cam.y + sy}px) scale(${cam.s}) rotate(${cam.r}deg)`, filter }}>
        <Video src={staticFile(shot.src)} muted playbackRate={shot.playbackRate} objectFit="cover" style={{ width: "100%", height: "100%" }} />
      </AbsoluteFill>
      <SpeedLines seed={seed} strength={speed} />
      <Particles seed={seed} bursts={hits} ambient={shot.fx.includes("dust")} debris={shot.fx.includes("debris")} />
      {shot.fx.includes("shockwave") ? <Shockwave events={hits.slice(-1)} /> : null}
      {shot.fx.includes("lightning") ? <Lightning seed={seed} events={hits.length ? hits : [Math.floor(shot.durationInFrames * 0.4)]} /> : null}
      <AbsoluteFill style={{ backgroundColor: "white", opacity: Math.max(flash, cutFlash) }} />
    </AbsoluteFill>
  );
};

const presentation = (kind: string, i: number) => {
  if (kind === "whip") return slide({ direction: i % 2 ? "from-left" : "from-right" });
  return fade();
};

export const AnimeCut: React.FC<CutProps> = ({ shots, sfx, dialogue, ambience }) => {
  const frame = useCurrentFrame();
  const { durationInFrames, fps } = useVideoConfig();
  const fadeIn = interpolate(frame, [0, 0.3 * fps], [1, 0], { extrapolateRight: "clamp" });
  const fadeOut = interpolate(frame, [durationInFrames - 0.4 * fps, durationInFrames - 1], [0, 1], { extrapolateLeft: "clamp" });
  return (
    <AbsoluteFill style={{ backgroundColor: "black" }}>
      <TransitionSeries>
        {shots.flatMap((s, i) => {
          const items: React.ReactNode[] = [];
          if (i > 0 && s.transitionFrames > 0) {
            items.push(
              <TransitionSeries.Transition key={`t${i}`} presentation={presentation(s.transition, i)}
                timing={linearTiming({ durationInFrames: s.transitionFrames })} />,
            );
          }
          items.push(
            <TransitionSeries.Sequence key={`s${i}`} durationInFrames={s.durationInFrames} name={`Shot ${i + 1}`}>
              <ShotLayer shot={s} index={i} />
            </TransitionSeries.Sequence>,
          );
          return items;
        })}
      </TransitionSeries>
      <AbsoluteFill style={{ background: "radial-gradient(ellipse at center, rgba(0,0,0,0) 58%, rgba(0,0,0,0.5) 100%)" }} />
      <AbsoluteFill style={{ backgroundColor: "black", opacity: Math.max(fadeIn, fadeOut) }} />
      {ambience ? <Audio src={staticFile(ambience.src)} volume={ambience.volume} loop /> : null}
      {sfx.map((c, i) => (
        <Sequence key={`fx${i}`} from={c.from} name={`SFX ${c.src.split("/").pop()}`}>
          <Audio src={staticFile(c.src)} volume={c.volume} />
        </Sequence>
      ))}
      {dialogue.map((c, i) => (
        <Sequence key={`dl${i}`} from={c.from} name={`Line ${i + 1}`}>
          <Audio src={staticFile(c.src)} volume={c.volume} />
        </Sequence>
      ))}
    </AbsoluteFill>
  );
};
