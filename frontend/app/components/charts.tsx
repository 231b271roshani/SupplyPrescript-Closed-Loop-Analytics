"use client";

import { useState } from "react";
import type { RiskLevel } from "@/lib/api";
import { RISK_META, fmtDays, fmtUsd, fmtUsdCompact } from "./ui";

/*
 * Hand-rolled SVG/CSS charts. Colour roles (validated against the slate-900 surface,
 * dark mode, with the dataviz validator: CVD ΔE 27.5, all checks pass):
 *   series-1  #338ced  blue    – estimate / action spend / "cheaper than expected"
 *   series-2  #e76624  orange  – realised / delay penalty
 *   diverge+  #eb6263  red     – "costlier than estimated" arm of the calibration chart
 * Text always uses slate ink tokens, never the series colour.
 */
export const C = {
  s1: "#338ced",
  s2: "#e76624",
  up: "#eb6263",
  grid: "#1e293b",
  axis: "#334155",
  ink: "#e2e8f0",
  ink2: "#94a3b8",
  surface: "#0f172a",
} as const;

function niceMax(v: number): number {
  if (v <= 0) return 1;
  const exp = Math.pow(10, Math.floor(Math.log10(v)));
  const f = v / exp;
  const nf = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  return nf * exp;
}

function ticks(max: number, count = 4): number[] {
  return Array.from({ length: count + 1 }, (_, i) => (max / count) * i);
}

/** Path for a vertical column with 4px rounded top, square at the baseline. */
function columnPath(x: number, y: number, w: number, h: number, r = 4): string {
  if (h <= 0) return "";
  const rr = Math.min(r, w / 2, h);
  return `M${x},${y + h} V${y + rr} Q${x},${y} ${x + rr},${y} H${x + w - rr} Q${x + w},${y} ${x + w},${y + rr} V${y + h} Z`;
}

export function LegendItem({ color, label, hollow = false }: { color: string; label: string; hollow?: boolean }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-slate-400">
      <span
        aria-hidden="true"
        className="inline-block h-2.5 w-2.5 rounded-sm"
        style={hollow ? { border: `2px solid ${color}` } : { backgroundColor: color }}
      />
      {label}
    </span>
  );
}

/* ---------------- probability meter ---------------- */

export function ProbabilityBar({ value, level }: { value: number | null; level: RiskLevel | null }) {
  if (value === null || value === undefined) return <span className="text-xs text-slate-500">no model</span>;
  const color = level ? RISK_META[level].color : C.ink2;
  const pct = Math.max(0, Math.min(1, value)) * 100;
  return (
    <div className="flex min-w-[8rem] items-center gap-2">
      <div
        className="h-2 flex-1 overflow-hidden rounded-full bg-slate-800"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pct)}
        aria-label="Delay probability"
      >
        <div className="h-full rounded-full" style={{ width: `${pct}%`, backgroundColor: color }} />
      </div>
      <span className="w-10 text-right text-xs tabular-nums text-slate-200">{pct.toFixed(0)}%</span>
    </div>
  );
}

/* ---------------- option cost composition (action spend + delay penalty vs baseline) ---------------- */

export function CostStackBar({
  actionCost,
  penaltyCost,
  baseline,
  scaleMax,
}: {
  actionCost: number;
  penaltyCost: number;
  baseline: number;
  scaleMax: number;
}) {
  const max = scaleMax > 0 ? scaleMax : 1;
  const a = (actionCost / max) * 100;
  const p = (penaltyCost / max) * 100;
  const b = Math.min(100, (baseline / max) * 100);
  return (
    <div
      className="relative pt-4"
      role="img"
      aria-label={`Total cost ${fmtUsd(actionCost + penaltyCost)}: action spend ${fmtUsd(actionCost)} plus delay penalty ${fmtUsd(
        penaltyCost,
      )}. Do-nothing baseline ${fmtUsd(baseline)}.`}
    >
      <div className="flex h-3 w-full gap-[2px]">
        {a > 0 && (
          <div
            title={`Action spend ${fmtUsd(actionCost)}`}
            className={p > 0 ? "h-full" : "h-full rounded-r"}
            style={{ width: `${a}%`, backgroundColor: C.s1 }}
          />
        )}
        {p > 0 && (
          <div
            title={`Expected delay penalty ${fmtUsd(penaltyCost)}`}
            className="h-full rounded-r"
            style={{ width: `${p}%`, backgroundColor: C.s2 }}
          />
        )}
      </div>
      {/* baseline marker */}
      <div className="absolute top-0 bottom-0" style={{ left: `calc(${b}% - 1px)` }} aria-hidden="true">
        <div className="h-full w-0.5 bg-slate-300" />
      </div>
      <div
        className="absolute top-0 text-[10px] whitespace-nowrap text-slate-400"
        style={b > 60 ? { right: `${100 - b}%`, paddingRight: 4 } : { left: `${b}%`, paddingLeft: 4 }}
        aria-hidden="true"
      >
        do nothing {fmtUsdCompact(baseline)}
      </div>
    </div>
  );
}

/* ---------------- cost vs residual delay scatter ---------------- */

export interface ScatterPoint {
  id: string;
  label: string;
  delay: number;
  cost: number;
  baseline?: boolean;
}

export function CostDelayScatter({
  points,
  maxDelay,
  selectedId,
}: {
  points: ScatterPoint[];
  maxDelay?: number;
  selectedId?: string;
}) {
  const [hover, setHover] = useState<string | null>(null);
  const W = 360;
  const H = 220;
  const m = { l: 52, r: 16, t: 14, b: 36 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const xMax = niceMax(Math.max(1, ...points.map((p) => p.delay), maxDelay ?? 0) * 1.05);
  const yMax = niceMax(Math.max(1, ...points.map((p) => p.cost)) * 1.1);
  const x = (v: number) => m.l + (v / xMax) * iw;
  const y = (v: number) => m.t + ih - (v / yMax) * ih;
  const hovered = points.find((p) => p.id === hover);

  return (
    <figure className="w-full">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="h-auto w-full"
        role="img"
        aria-label={`Total cost versus expected residual delay. ${points
          .map((p) => `${p.label}: ${fmtUsd(p.cost)}, ${fmtDays(p.delay)}`)
          .join("; ")}.`}
      >
        {ticks(yMax).map((t) => (
          <g key={`y${t}`}>
            <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} stroke={C.grid} strokeWidth={1} />
            <text x={m.l - 6} y={y(t)} dy="0.32em" textAnchor="end" fontSize={10} fill={C.ink2}>
              {fmtUsdCompact(t)}
            </text>
          </g>
        ))}
        {ticks(xMax).map((t) => (
          <text key={`x${t}`} x={x(t)} y={H - m.b + 14} textAnchor="middle" fontSize={10} fill={C.ink2}>
            {Number.isInteger(t) ? t : t.toFixed(1)}
          </text>
        ))}
        <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} stroke={C.axis} strokeWidth={1} />
        <text x={m.l + iw / 2} y={H - 4} textAnchor="middle" fontSize={10} fill={C.ink2}>
          Expected residual delay (days) — faster ←
        </text>
        {maxDelay !== undefined && maxDelay <= xMax && (
          <g>
            <line x1={x(maxDelay)} x2={x(maxDelay)} y1={m.t} y2={y(0)} stroke={C.axis} strokeWidth={1} />
            <text x={x(maxDelay) - 4} y={m.t + 8} textAnchor="end" fontSize={9} fill={C.ink2}>
              max delay
            </text>
          </g>
        )}
        {points.map((p) => {
          const active = p.id === hover || p.id === selectedId;
          return (
            <g
              key={p.id}
              tabIndex={0}
              role="img"
              aria-label={`${p.label}: total cost ${fmtUsd(p.cost)}, residual delay ${fmtDays(p.delay)}`}
              onMouseEnter={() => setHover(p.id)}
              onMouseLeave={() => setHover(null)}
              onFocus={() => setHover(p.id)}
              onBlur={() => setHover(null)}
              className="cursor-default outline-none"
            >
              <circle cx={x(p.delay)} cy={y(p.cost)} r={14} fill="transparent" />
              <circle
                cx={x(p.delay)}
                cy={y(p.cost)}
                r={active ? 7 : 5.5}
                fill={p.baseline ? C.surface : C.s1}
                stroke={p.baseline ? C.ink2 : C.surface}
                strokeWidth={2}
              />
              <text
                x={x(p.delay) + 9}
                y={y(p.cost) - 8}
                fontSize={10}
                fontWeight={active ? 700 : 500}
                fill={p.baseline ? C.ink2 : C.ink}
              >
                {p.baseline ? "Do nothing" : `#${p.id}`}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className="mt-1 min-h-[1.25rem] text-xs text-slate-400" aria-live="polite">
        {hovered ? (
          <span className="text-slate-200">
            {hovered.label}: {fmtUsd(hovered.cost)} total · {fmtDays(hovered.delay)} residual delay
          </span>
        ) : (
          "Lower-left is better: cheaper and faster. Hover or focus a point for values."
        )}
      </figcaption>
    </figure>
  );
}

/* ---------------- estimated vs realised total cost per decision ---------------- */

export interface EstRealRow {
  id: number;
  estimated: number;
  realised: number | null;
}

export function EstimatedVsRealisedChart({ rows }: { rows: EstRealRow[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const groupW = 44;
  const m = { l: 56, r: 12, t: 16, b: 34 };
  const W = Math.max(360, m.l + m.r + rows.length * groupW);
  const H = 240;
  const ih = H - m.t - m.b;
  const yMax = niceMax(Math.max(1, ...rows.flatMap((r) => [r.estimated, r.realised ?? 0])) * 1.08);
  const y = (v: number) => m.t + ih - (v / yMax) * ih;
  const barW = 14;
  const hovered = rows.find((r) => r.id === hover);

  return (
    <figure className="w-full">
      <div className="mb-2 flex flex-wrap gap-4">
        <LegendItem color={C.s1} label="Estimated total cost" />
        <LegendItem color={C.s2} label="Realised total cost" />
      </div>
      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          style={{ minWidth: Math.min(W, 900) }}
          className="h-auto w-full"
          role="img"
          aria-label="Estimated versus realised total cost per decision. A table view is available."
        >
          {ticks(yMax).map((t) => (
            <g key={t}>
              <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} stroke={C.grid} strokeWidth={1} />
              <text x={m.l - 6} y={y(t)} dy="0.32em" textAnchor="end" fontSize={10} fill={C.ink2}>
                {fmtUsdCompact(t)}
              </text>
            </g>
          ))}
          {rows.map((r, i) => {
            const gx = m.l + i * groupW + (groupW - (barW * 2 + 2)) / 2;
            const active = hover === r.id;
            return (
              <g
                key={r.id}
                tabIndex={0}
                role="img"
                aria-label={`Decision ${r.id}: estimated ${fmtUsd(r.estimated)}, realised ${
                  r.realised === null ? "pending" : fmtUsd(r.realised)
                }`}
                onMouseEnter={() => setHover(r.id)}
                onMouseLeave={() => setHover(null)}
                onFocus={() => setHover(r.id)}
                onBlur={() => setHover(null)}
                className="outline-none"
              >
                <rect
                  x={m.l + i * groupW}
                  y={m.t}
                  width={groupW}
                  height={ih}
                  fill={active ? "#1e293b" : "transparent"}
                  opacity={0.6}
                />
                <path d={columnPath(gx, y(r.estimated), barW, y(0) - y(r.estimated))} fill={C.s1} />
                {r.realised !== null ? (
                  <path d={columnPath(gx + barW + 2, y(r.realised), barW, y(0) - y(r.realised))} fill={C.s2} />
                ) : (
                  <text x={gx + barW + 2 + barW / 2} y={y(0) - 4} textAnchor="middle" fontSize={9} fill={C.ink2}>
                    …
                  </text>
                )}
                <text x={m.l + i * groupW + groupW / 2} y={H - m.b + 14} textAnchor="middle" fontSize={10} fill={C.ink2}>
                  #{r.id}
                </text>
              </g>
            );
          })}
          <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} stroke={C.axis} strokeWidth={1} />
          <text x={m.l} y={H - 4} fontSize={10} fill={C.ink2}>
            Decision id (… = outcome pending)
          </text>
        </svg>
      </div>
      <figcaption className="mt-1 min-h-[1.25rem] text-xs text-slate-400" aria-live="polite">
        {hovered ? (
          <span className="text-slate-200">
            Decision #{hovered.id}: estimated {fmtUsd(hovered.estimated)} · realised{" "}
            {hovered.realised === null ? "pending" : fmtUsd(hovered.realised)}
            {hovered.realised !== null &&
              ` · error ${(((hovered.realised - hovered.estimated) / Math.max(hovered.estimated, 1)) * 100).toFixed(1)}%`}
          </span>
        ) : (
          "Hover or focus a decision for exact values."
        )}
      </figcaption>
    </figure>
  );
}

/* ---------------- calibration multipliers, diverging around 1.0x ---------------- */

export interface CalibrationRow {
  key: string;
  label: string;
  multiplier: number;
  observations: number;
}

export function CalibrationBars({ rows }: { rows: CalibrationRow[] }) {
  const maxDev = Math.max(0.25, ...rows.map((r) => Math.abs(r.multiplier - 1) * 1.15));
  const pos = (v: number) => 50 + ((v - 1) / maxDev) * 50;
  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-4">
        <LegendItem color={C.s1} label="Cheaper than estimated (< 1.0x)" />
        <LegendItem color={C.up} label="Costlier than estimated (> 1.0x)" />
      </div>
      <ul className="space-y-3">
        {rows.map((r) => {
          const p = Math.max(0, Math.min(100, pos(r.multiplier)));
          const left = Math.min(50, p);
          const width = Math.abs(p - 50);
          const up = r.multiplier > 1;
          return (
            <li key={r.key} className="grid grid-cols-[minmax(7rem,10rem)_1fr_4.5rem] items-center gap-3">
              <span className="truncate text-sm text-slate-200" title={r.label}>
                {r.label}
                <span className="block text-[11px] text-slate-500">{r.observations} obs.</span>
              </span>
              <div
                className="relative h-4"
                role="img"
                aria-label={`${r.label}: cost multiplier ${r.multiplier.toFixed(2)}x from ${r.observations} observations`}
                title={`${r.label}: ${r.multiplier.toFixed(3)}x (${r.observations} observations)`}
              >
                <div className="absolute inset-x-0 top-1/2 h-px bg-slate-800" />
                <div
                  className={`absolute top-0.5 bottom-0.5 ${up ? "rounded-r" : "rounded-l"}`}
                  style={{ left: `${left}%`, width: `${Math.max(width, 0.5)}%`, backgroundColor: up ? C.up : C.s1 }}
                />
                <div className="absolute top-[-2px] bottom-[-2px] left-1/2 w-px bg-slate-400" />
              </div>
              <span className="text-right text-sm tabular-nums text-slate-100">{r.multiplier.toFixed(2)}x</span>
            </li>
          );
        })}
      </ul>
      <div className="mt-2 grid grid-cols-[minmax(7rem,10rem)_1fr_4.5rem] gap-3 text-[10px] text-slate-500">
        <span />
        <div className="flex justify-between">
          <span>{(1 - maxDev).toFixed(2)}x</span>
          <span>1.0x (estimate exact)</span>
          <span>{(1 + maxDev).toFixed(2)}x</span>
        </div>
        <span />
      </div>
    </div>
  );
}
