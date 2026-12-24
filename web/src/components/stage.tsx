"use client";

import { type ReactNode, useEffect, useRef, useState } from "react";
import type { Region, Report } from "@/generated/report";
import { describe } from "@/lib/format";
import { type Layer, type Marks, paint } from "@/lib/maps";

type Outline = NonNullable<Report["views"]>[number]["outline"];

type Props = {
  image: string;
  alt: string;
  width: number;
  height: number;
  marks: Marks | null;
  layer: Layer;
  regions: readonly Region[];
  selected: number | null;
  onSelect: (rank: number) => void;
  outline?: Outline;
  children: ReactNode;
};

const ZOOMS = [1, 2, 4] as const;
const FEW = 10; // numbered areas on a small map, where more of them would cover each other

/** A photo or map with one layer of marks, numbered areas and the outline of the current camera view. */
export function Stage({
  image,
  alt,
  width,
  height,
  marks,
  layer,
  regions,
  selected,
  onSelect,
  outline,
  children,
}: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState<(typeof ZOOMS)[number]>(1);

  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context || !marks) return;
    context.canvas.width = marks.width;
    context.canvas.height = marks.height;
    context.putImageData(new ImageData(paint(marks, layer), marks.width, marks.height), 0, 0);
  }, [marks, layer]);

  // Bring a chosen area into view inside the frame, without moving the page.
  useEffect(() => {
    const box = regions.find((region) => region.rank === selected)?.box;
    const view = frame.current;
    if (!box || !view || zoom === 1) return;
    const scale = view.scrollWidth / width;
    view.scrollTo({
      left: (box[0] + box[2] / 2) * scale - view.clientWidth / 2,
      top: (box[1] + box[3] / 2) * scale - view.clientHeight / 2,
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
    });
  }, [selected, zoom, regions, width]);

  const at = (value: number, whole: number) => `${(100 * value) / whole}%`;
  return (
    <>
      <div
        ref={frame}
        tabIndex={0}
        role="group"
        aria-label={`${alt}. Scroll to move when zoomed in.`}
        className="max-h-[62vh] min-h-56 w-full overflow-auto bg-ground"
        style={{ aspectRatio: `${width} / ${height}` }}
      >
        <div
          className="@container relative mx-auto"
          style={{ width: `calc(min(100%, 62vh * ${width / height}) * ${zoom})`, aspectRatio: `${width} / ${height}` }}
        >
          <img src={image} alt={alt} className="absolute inset-0 size-full" />
          <canvas ref={canvas} aria-hidden className={`absolute inset-0 size-full ${marks ? "" : "invisible"}`} />
          {outline && (
            <svg aria-hidden viewBox={`0 0 ${width} ${height}`} className="absolute inset-0 size-full">
              <polygon
                points={outline.map((corner) => corner.join(",")).join(" ")}
                vectorEffect="non-scaling-stroke"
                className="fill-focus/10 stroke-focus stroke-2"
              />
            </svg>
          )}
          {layer !== "photo" &&
            regions.map((region, place) => {
              const [left, top, wide, high] = region.box;
              const active = region.rank === selected;
              return (
                <button
                  key={region.rank}
                  type="button"
                  aria-label={describe(region)}
                  aria-pressed={active}
                  onClick={() => onSelect(region.rank)}
                  className={`absolute min-h-6 min-w-6 cursor-pointer border-2 transition-shadow ${
                    region.rank > FEW && !active ? "@max-2xl:hidden" : ""
                  } ${
                    active ? "border-ink shadow-[0_0_0_2px_white]" : "border-white shadow-[0_0_0_1px_var(--color-ink)]"
                  }`}
                  style={{
                    left: at(left, width),
                    top: at(top, height),
                    width: at(wide, width),
                    height: at(high, height),
                    // Where areas crowd together, the most important number stays readable.
                    zIndex: active ? regions.length + 1 : regions.length - place,
                  }}
                >
                  <span
                    className={`absolute -left-0.5 border border-ink px-1 text-sm leading-5 font-medium ${
                      top > 0.1 * height ? "bottom-full" : "top-full"
                    } ${active ? "bg-ink text-paper" : "bg-paper text-ink"}`}
                  >
                    {region.rank}
                  </span>
                </button>
              );
            })}
        </div>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-t border-line px-3 py-2">
        {children}
        <div className="flex border border-line" role="group" aria-label="Zoom">
          {ZOOMS.map((value) => (
            <button
              key={value}
              type="button"
              aria-pressed={zoom === value}
              onClick={() => setZoom(value)}
              className={`px-3 py-1 text-sm transition-colors ${zoom === value ? "bg-ink text-paper" : "hover:bg-ground"}`}
            >
              {value}×
            </button>
          ))}
        </div>
      </div>
    </>
  );
}
