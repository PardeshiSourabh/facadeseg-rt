"use client";

import { useCallback, useEffect, useState } from "react";
import { LayerToggle } from "@/components/layer-toggle";
import { Legend } from "@/components/legend";
import { Panel } from "@/components/panel";
import { Replay } from "@/components/replay";
import { Stage } from "@/components/stage";
import { CleaningList, SurfaceTable } from "@/components/tables";
import { type Address, type Inspection, folderAddress, openInspection } from "@/lib/inspection";
import type { Layer } from "@/lib/maps";
import { asset } from "@/lib/site";

const NUMBERED = 20; // more numbers than this hide the map
const example: Address = (path) => asset(`data/example/${path}`);

export function InspectionBoard() {
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [layer, setLayer] = useState<Layer>("dirt");
  const [selected, setSelected] = useState<number | null>(null);
  const [current, setCurrent] = useState(0);

  const accept = useCallback((opened: Inspection) => {
    setInspection(opened);
    setSelected(null);
    setCurrent(0);
    setProblem(null);
  }, []);
  const refuse = useCallback((error: unknown) => {
    setProblem(error instanceof Error ? error.message : String(error));
  }, []);

  useEffect(() => {
    openInspection(example).then(accept, refuse);
  }, [accept, refuse]);

  const openFolder = async (files: File[]) => openInspection(folderAddress(files));

  const plan = inspection?.plan;
  const select = (rank: number) => {
    setSelected(rank === selected ? null : rank);
    const view = plan?.views.findIndex(({ name }) => name === plan.regions[rank - 1]?.best_view) ?? -1;
    if (rank !== selected && view >= 0) setCurrent(view);
  };

  return (
    <>
      <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold">Facade Inspection</h1>
          <p className="text-muted">
            {plan ? `${plan.source}, ${plan.views.length} views, model ${plan.model.version}` : "Loading the example"}
          </p>
        </div>
        <label className="cursor-pointer border border-ink bg-paper px-4 py-1.5 font-medium transition-colors focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-focus hover:bg-ink hover:text-paper">
          Open Your Own Inspection
          <input
            type="file"
            className="sr-only"
            multiple
            webkitdirectory=""
            onChange={({ target }) => {
              const files = [...(target.files ?? [])];
              if (files.length) openFolder(files).then(accept, refuse);
            }}
          />
        </label>
      </div>
      {problem && (
        <p role="alert" className="mb-4 border border-dirty bg-paper px-3 py-2">
          {problem}
        </p>
      )}
      {inspection && plan && (
        <div className="grid gap-4 xl:grid-cols-12">
          <Panel title="Facade Map" className="xl:col-span-8" aside={<LayerToggle value={layer} onChange={setLayer} />}>
            <Stage
              image={inspection.address("map.jpg")}
              alt="Stitched map of the facade"
              width={plan.width}
              height={plan.height}
              marks={inspection.marks}
              layer={layer}
              regions={plan.regions.filter(({ rank }) => rank <= NUMBERED || rank === selected)}
              selected={selected}
              onSelect={select}
              outline={plan.views[current]?.outline ?? null}
            >
              <Legend layer={layer} />
            </Stage>
          </Panel>
          <Panel title="Cleaning List" className="xl:col-span-4 xl:h-0 xl:min-h-full">
            <CleaningList regions={plan.regions} views={plan.views} selected={selected} onSelect={select} />
          </Panel>
          {plan.views.length > 1 && (
            <Panel title="Flight Replay" className="xl:col-span-8">
              <Replay views={plan.views} current={current} onSeek={setCurrent} address={inspection.address} />
            </Panel>
          )}
          <Panel title="Surfaces" className="xl:col-span-4">
            <SurfaceTable summary={plan.summary} />
            <p className="p-3 text-sm text-muted">
              Windows are found but not judged, because no training data shows dirt on glass. Damage such as peeling
              paint can be marked as dirty, so look at an area before you wash it.
            </p>
          </Panel>
        </div>
      )}
    </>
  );
}
