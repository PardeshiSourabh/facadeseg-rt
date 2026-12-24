"use client";

import { type DragEvent, useCallback, useState } from "react";
import type { Report } from "@/generated/report";
import { LayerToggle } from "@/components/layer-toggle";
import { Legend } from "@/components/legend";
import { Panel } from "@/components/panel";
import { Stage } from "@/components/stage";
import { CleaningList, SurfaceTable } from "@/components/tables";
import { percent } from "@/lib/format";
import type { Layer, Marks } from "@/lib/maps";
import { buildReport } from "@/lib/report";
import { asset } from "@/lib/site";
import { type ModelState, useSegmenter } from "@/lib/use-segmenter";

type Shown = { image: string; report: Report; marks: Marks; milliseconds: number };

function modelLine(model: ModelState): string {
  if (model.status === "failed") return model.message;
  if (model.status === "ready") return `Model ${model.info.version} is ready. Photos stay on this device.`;
  return model.share === null ? "Downloading the model" : `Downloading the model, ${percent(model.share, 0)} done`;
}

export function PhotoLab() {
  const { model, segment } = useSegmenter();
  const [shown, setShown] = useState<Shown | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [layer, setLayer] = useState<Layer>("dirt");
  const [selected, setSelected] = useState<number | null>(null);

  const process = useCallback(
    async (name: string, photo: Blob) => {
      if (model.status !== "ready") return;
      setBusy(true);
      setProblem(null);
      try {
        const bitmap = await createImageBitmap(photo).catch(() => {
          throw new Error(`${name} is not a picture this browser can open.`);
        });
        const size = { width: bitmap.width, height: bitmap.height };
        const { maps, milliseconds } = await segment(bitmap);
        const { report, marks } = buildReport(name, maps, model.info, size);
        setShown((before) => {
          if (before) URL.revokeObjectURL(before.image);
          return { image: URL.createObjectURL(photo), report, marks, milliseconds };
        });
        setSelected(null);
      } catch (error) {
        setProblem(error instanceof Error ? error.message : String(error));
      } finally {
        setBusy(false);
      }
    },
    [model, segment],
  );

  const drop = (event: DragEvent) => {
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    if (file) void process(file.name, file);
  };
  const waiting = model.status !== "ready" || busy;
  const button = "border border-ink bg-paper px-4 py-1.5 font-medium transition-colors";
  const live = waiting ? "cursor-default opacity-50" : "cursor-pointer hover:bg-ink hover:text-paper";
  const report = shown?.report;

  return (
    <div onDragOver={(event) => event.preventDefault()} onDrop={drop}>
      <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold">Try a Photo</h1>
          <p role="status" className="text-muted">
            {busy ? "Looking for dirt" : modelLine(model)}
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            disabled={waiting}
            className={`${button} ${live}`}
            onClick={async () => process("sample.jpg", await (await fetch(asset("data/sample.jpg"))).blob())}
          >
            Use the Sample
          </button>
          <label
            className={`${button} ${live} focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-focus`}
          >
            Choose a Photo
            <input
              type="file"
              accept="image/*"
              className="sr-only"
              disabled={waiting}
              onChange={({ target }) => {
                const file = target.files?.[0];
                if (file) void process(file.name, file);
                target.value = "";
              }}
            />
          </label>
        </div>
      </div>
      {problem && (
        <p role="alert" className="mb-4 border border-dirty bg-paper px-3 py-2">
          {problem}
        </p>
      )}
      {shown && report ? (
        <div className="grid gap-4 xl:grid-cols-12">
          <Panel title="Result" className="xl:col-span-8" aside={<LayerToggle value={layer} onChange={setLayer} />}>
            <Stage
              image={shown.image}
              alt={report.source}
              width={report.width!}
              height={report.height!}
              marks={shown.marks}
              layer={layer}
              regions={(report.regions ?? []).filter(({ rank }) => rank <= 20 || rank === selected)}
              selected={selected}
              onSelect={(rank) => setSelected(rank === selected ? null : rank)}
            >
              <Legend layer={layer} />
            </Stage>
          </Panel>
          <div className="grid content-start gap-4 xl:col-span-4">
            <Panel title="Surfaces">
              <SurfaceTable summary={report.summary} />
              <p className="p-3 text-sm text-muted">
                This took {(shown.milliseconds / 1000).toFixed(1)} seconds on your device, on one processor core.
              </p>
            </Panel>
            <Panel
              title="Cleaning List"
              aside={
                <a
                  download={`${report.source.replace(/\.[^.]+$/, "")}.json`}
                  href={`data:application/json,${encodeURIComponent(JSON.stringify(report, null, 2))}`}
                  className="underline underline-offset-4 hover:decoration-2"
                >
                  Download the Report
                </a>
              }
            >
              <CleaningList
                regions={report.regions ?? []}
                selected={selected}
                onSelect={(rank) => setSelected(rank === selected ? null : rank)}
              />
            </Panel>
          </div>
        </div>
      ) : (
        <div className="flex min-h-[50vh] items-center justify-center border border-dashed border-muted bg-paper p-6">
          <p className="max-w-prose">
            Choose a photo of a building, or drop one here. Close views of painted or rendered walls work best, as a
            drone sees them. The model marks windows, doors and whatever blocks the view, and shows where the walls and
            doors look dirty.
          </p>
        </div>
      )}
    </div>
  );
}
