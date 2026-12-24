"use client";

import type { Region, Report } from "@/generated/report";
import { areaShare, capital, describe, percent, viewName } from "@/lib/format";

type ListProps = {
  regions: readonly Region[];
  views?: Report["views"];
  selected: number | null;
  onSelect: (rank: number) => void;
};

const HEAD = "px-2 py-2 text-left align-bottom text-sm font-medium text-muted sm:px-3";
const CELL = "px-2 py-1.5 whitespace-nowrap sm:px-3";

export function CleaningList({ regions, views = [], selected, onSelect }: ListProps) {
  if (!regions.length) return <p className="p-3">No area is dirty enough to list.</p>;
  const names = new Map(views.map((view, i) => [view.name, viewName(views, i)]));
  return (
    <div className="max-h-[60vh] min-h-0 grow overflow-auto xl:max-h-none">
      <table className="w-full border-collapse">
        <caption className="sr-only">Dirty areas in the order to clean them, largest and most certain first</caption>
        <thead className="sticky top-0 bg-paper shadow-[0_1px_0_var(--color-line)]">
          <tr>
            <th scope="col" className={HEAD}>
              Order
            </th>
            <th scope="col" className={HEAD}>
              Surface
            </th>
            <th scope="col" className={`${HEAD} text-right`}>
              Share of Facade
            </th>
            <th scope="col" className={`${HEAD} text-right`}>
              Certainty
            </th>
            {names.size > 0 && (
              <th scope="col" className={HEAD}>
                Best View
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {regions.map((region) => {
            const active = region.rank === selected;
            return (
              <tr
                key={region.rank}
                onClick={() => onSelect(region.rank)}
                className={`cursor-pointer border-b border-line transition-colors ${active ? "bg-ink text-paper" : "hover:bg-ground"}`}
              >
                <td className={CELL}>
                  <button
                    type="button"
                    aria-label={describe(region)}
                    aria-pressed={active}
                    className="min-w-6 text-left"
                  >
                    {region.rank}
                  </button>
                </td>
                <td className={CELL}>{capital(region.part)}</td>
                <td className={`${CELL} text-right`}>{areaShare(region.share_of_facade)}</td>
                <td className={`${CELL} text-right`}>{percent(region.soiling, 0)}</td>
                {names.size > 0 && <td className={CELL}>{names.get(region.best_view ?? "")}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function SurfaceTable({ summary }: { summary: Report["summary"] }) {
  const value = (share: number | null) => (share === null ? "Not judged" : percent(share));
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse">
        <caption className="sr-only">Dirt per surface</caption>
        <thead className="border-b border-line">
          <tr>
            <th scope="col" className={HEAD}>
              Surface
            </th>
            <th scope="col" className={`${HEAD} text-right`}>
              Share of Facade
            </th>
            <th scope="col" className={`${HEAD} text-right`}>
              Dirty
            </th>
            <th scope="col" className={`${HEAD} text-right`}>
              Needs a Closer Look
            </th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(summary.by_part ?? {}).map(([part, shares]) => (
            <tr key={part} className="border-b border-line">
              <th scope="row" className={`${CELL} text-left font-normal`}>
                {capital(part)}
              </th>
              <td className={`${CELL} text-right`}>{percent(shares.share_of_facade)}</td>
              <td className={`${CELL} text-right`}>{value(shares.soiled_share)}</td>
              <td className={`${CELL} text-right`}>{value(shares.unsure_share)}</td>
            </tr>
          ))}
          <tr className="font-medium">
            <th scope="row" className={`${CELL} text-left font-medium`}>
              All Judged
            </th>
            <td className={`${CELL} text-right`}>{percent(summary.assessed_share ?? 0)}</td>
            <td className={`${CELL} text-right`}>{percent(summary.soiled_share)}</td>
            <td className={`${CELL} text-right`}>{percent(summary.unsure_share)}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
