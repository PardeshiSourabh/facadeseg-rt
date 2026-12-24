"use client";

import { type PointerEvent, useMemo, useState } from "react";
import type { Report } from "@/generated/report";
import { percent, viewName } from "@/lib/format";

type View = NonNullable<Report["views"]>[number];

const SERIES = [
  { key: "soiled_share", name: "Dirty", colour: "var(--color-dirty)" },
  { key: "unsure_share", name: "Needs a Closer Look", colour: "var(--color-check)" },
] as const;

const STEPS = [0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1];

/** Share of the walls and doors in each view, with a line at the view being shown. */
export function ShareChart({
  views,
  current,
  onSeek,
}: {
  views: View[];
  current: number;
  onSeek: (i: number) => void;
}) {
  const [hovered, setHovered] = useState<number | null>(null);
  const [asTable, setAsTable] = useState(false);
  const top = useMemo(() => {
    const highest = Math.max(...views.flatMap((view) => [view.soiled_share, view.unsure_share]));
    return STEPS.find((step) => step >= highest) ?? 1;
  }, [views]);
  const x = (i: number) => (views.length > 1 ? (100 * i) / (views.length - 1) : 50);
  const y = (share: number) => 100 - (100 * share) / top;

  const nearest = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const along = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
    return Math.round(along * (views.length - 1));
  };
  const read = hovered === null ? undefined : views[hovered];

  return (
    <div>
      <div className="mb-2 flex items-start justify-between gap-4 text-sm">
        <ul className="flex flex-wrap gap-x-4 text-muted">
          {SERIES.map(({ key, name, colour }) => (
            <li key={key} className="flex items-center gap-1.5">
              <span aria-hidden className="h-0.5 w-4" style={{ background: colour }} />
              {name}
            </li>
          ))}
        </ul>
        <button
          type="button"
          aria-pressed={asTable}
          onClick={() => setAsTable(!asTable)}
          className={`border border-line px-2 transition-colors ${asTable ? "bg-ink text-paper" : "hover:bg-ground"}`}
        >
          Table
        </button>
      </div>
      <div className="grid">
        <div className={`h-32 overflow-y-auto [grid-area:1/1] ${asTable ? "" : "invisible"}`}>
          <table className="w-full text-sm">
            <caption className="sr-only">Share of the walls and doors in each view</caption>
            <thead className="sticky top-0 bg-paper">
              <tr>
                <th scope="col" className="text-left font-medium text-muted">
                  View
                </th>
                {SERIES.map(({ key, name }) => (
                  <th key={key} scope="col" className="text-right font-medium text-muted">
                    {name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {views.map((view, i) => (
                <tr key={view.name}>
                  <th scope="row" className="text-left font-normal">
                    {viewName(views, i)}
                  </th>
                  {SERIES.map(({ key }) => (
                    <td key={key} className="text-right">
                      {percent(view[key])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className={`grid grid-cols-[auto_1fr] gap-x-2 [grid-area:1/1] ${asTable ? "invisible" : ""}`}>
          <div aria-hidden className="flex h-32 flex-col justify-between text-right text-sm leading-none text-muted">
            {[top, top / 2, 0].map((tick) => (
              <span key={tick}>{percent(tick, top < 0.1 ? 1 : 0)}</span>
            ))}
          </div>
          <div
            className="relative h-32 cursor-pointer touch-none"
            onPointerMove={(event) => {
              setHovered(nearest(event));
              if (event.buttons === 1) onSeek(nearest(event));
            }}
            onPointerLeave={() => setHovered(null)}
            onPointerDown={(event) => onSeek(nearest(event))}
          >
            <svg
              role="img"
              aria-label={`Dirt in ${views.length} views, up to ${percent(Math.max(...views.map((v) => v.soiled_share)))} of the walls and doors`}
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              className="absolute inset-0 size-full overflow-visible"
            >
              {[0, 50, 100].map((line) => (
                <line
                  key={line}
                  x1={0}
                  x2={100}
                  y1={line}
                  y2={line}
                  vectorEffect="non-scaling-stroke"
                  className="stroke-line"
                />
              ))}
              {SERIES.map(({ key, colour }) => (
                <polyline
                  key={key}
                  points={views.map((view, i) => `${x(i)},${y(view[key])}`).join(" ")}
                  fill="none"
                  stroke={colour}
                  strokeWidth={2}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  vectorEffect="non-scaling-stroke"
                />
              ))}
              {hovered !== null && (
                <line
                  x1={x(hovered)}
                  x2={x(hovered)}
                  y1={0}
                  y2={100}
                  vectorEffect="non-scaling-stroke"
                  className="stroke-muted"
                />
              )}
              <line
                x1={x(current)}
                x2={x(current)}
                y1={0}
                y2={100}
                strokeWidth={2}
                vectorEffect="non-scaling-stroke"
                className="stroke-focus"
              />
            </svg>
            {read && hovered !== null && (
              <div
                className="pointer-events-none absolute top-1 z-10 border border-line bg-paper px-2 py-1 text-sm whitespace-nowrap"
                style={
                  hovered > views.length / 2
                    ? { right: `calc(${100 - x(hovered)}% + 8px)` }
                    : { left: `calc(${x(hovered)}% + 8px)` }
                }
              >
                <div className="text-muted">{viewName(views, hovered)}</div>
                {SERIES.map(({ key, name, colour }) => (
                  <div key={key} className="flex items-center gap-1.5">
                    <span aria-hidden className="h-0.5 w-3" style={{ background: colour }} />
                    <strong className="font-semibold tabular-nums">{percent(read[key])}</strong>
                    <span className="text-muted">{name}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
