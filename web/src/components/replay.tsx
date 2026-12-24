"use client";

import { Slider } from "radix-ui";
import { useEffect, useState } from "react";
import type { Report } from "@/generated/report";
import { percent, viewName } from "@/lib/format";
import { ShareChart } from "@/components/share-chart";

type Views = NonNullable<Report["views"]>;
type Props = { views: Views; current: number; onSeek: (index: number) => void; address: (path: string) => string };

const PHOTO_PAUSE = 1; // seconds between photos, which carry no time of their own

/** Steps through the recorded views at the pace they were filmed. */
export function Replay({ views, current, onSeek, address }: Props) {
  const [playing, setPlaying] = useState(false);
  const last = views.length - 1;
  const running = playing && current < last;
  const view = views[current]!;
  const name = viewName(views, current);

  useEffect(() => {
    if (!running) return;
    const [now, next] = [views[current]!.seconds, views[current + 1]!.seconds];
    const pause = now === null || next === null ? PHOTO_PAUSE : next - now;
    const timer = setTimeout(() => onSeek(current + 1), pause * 1000);
    return () => clearTimeout(timer);
  }, [running, current, views, onSeek]);

  // The neighbours are fetched early, so that playback does not flash.
  useEffect(() => {
    for (const near of views.slice(current + 1, current + 4)) new Image().src = address(near.image);
  }, [current, views, address]);

  return (
    <div className="grid gap-4 p-3 md:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div>
        <div className="flex aspect-[4/3] items-center justify-center bg-ground">
          <img src={address(view.image)} alt={`${name} with dirt marked`} className="max-h-full max-w-full" />
        </div>
        {view.seconds === null && <p className="mt-1 text-sm break-all text-muted">{view.name}</p>}
      </div>
      <div className="flex min-w-0 flex-col justify-between gap-4">
        <ShareChart views={views} current={current} onSeek={onSeek} />
        <div className="flex items-center gap-4">
          <button
            type="button"
            onClick={() => {
              if (current === last) onSeek(0);
              setPlaying(!running);
            }}
            className="w-20 shrink-0 border border-ink py-1.5 font-medium transition-colors hover:bg-ink hover:text-paper"
          >
            {running ? "Pause" : "Play"}
          </button>
          <Slider.Root
            min={0}
            max={last}
            step={1}
            value={[current]}
            onValueChange={([value]) => onSeek(value ?? 0)}
            className="relative flex h-6 grow touch-none items-center select-none"
          >
            <Slider.Track className="relative h-1 grow bg-line">
              <Slider.Range className="absolute h-full bg-focus" />
            </Slider.Track>
            <Slider.Thumb
              aria-label="View"
              aria-valuetext={`${name}, view ${current + 1} of ${views.length}`}
              className="block size-5 border-2 border-focus bg-paper"
            />
          </Slider.Root>
        </div>
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 tabular-nums sm:grid-cols-4">
          {[
            ["View", name],
            ["Dirty", percent(view.soiled_share)],
            ["Needs a Closer Look", percent(view.unsure_share)],
            ["On the Map", view.outline ? "Yes" : "No overlap"],
          ].map(([term, value]) => (
            <div key={term}>
              <dt className="text-sm text-muted">{term}</dt>
              <dd className="font-medium break-words">{value}</dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  );
}
