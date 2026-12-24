import type { Metadata } from "next";
import { Panel } from "@/components/panel";
import tables from "@/generated/evidence.json";
import examples from "@/generated/examples.jpg";
import { REPOSITORY } from "@/lib/site";

export const metadata: Metadata = { title: "Evidence" };

type Table = (typeof tables)[keyof typeof tables];

const CELL = "border-t border-line px-2 py-1.5 first:pl-3 last:pr-3";

function Results({ table }: { table: Table }) {
  const names = table.rows.some(([name]) => name!.length > 30) ? "min-w-52" : "min-w-28";
  return (
    <Panel title={table.title}>
      <p className="max-w-[75ch] p-3">{table.meaning}</p>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse">
          <caption className="sr-only">{table.title}</caption>
          <thead className="align-bottom text-sm text-muted">
            <tr>
              {table.columns.map((column, i) => (
                <th
                  key={column}
                  scope="col"
                  className={`px-2 py-2 font-medium first:pl-3 last:pr-3 ${i ? "text-right" : "text-left"}`}
                >
                  {column.replaceAll("-", "\u2011")}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map(([name, ...values], row) => (
              <tr key={row}>
                <th scope="row" className={`${CELL} ${names} text-left font-normal`}>
                  {name!.replaceAll("-", "\u2011")}
                </th>
                {values.map((value, i) => (
                  <td key={i} className={`${CELL} text-right whitespace-nowrap`}>
                    {value}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

export default function Page() {
  return (
    <>
      <div className="mb-4">
        <h1 className="text-2xl font-semibold">Evidence</h1>
        <p className="max-w-[75ch]">
          Every number on this page is written by the evaluation itself. The{" "}
          <a href={`${REPOSITORY}/tree/main/docs/results`} className="underline underline-offset-4 hover:decoration-2">
            raw result files
          </a>{" "}
          and the command that produced each one are in the repository.
        </p>
      </div>
      <div className="grid gap-4">
        <Results table={tables.summary} />
        <Panel title="Test Photos Picked by Rank">
          <p className="max-w-[75ch] p-3">
            The photos with labelled dirt were sorted by score, and the ones at the best tenth, the middle and the worst
            tenth are shown. Red was found, blue was missed, and amber was marked by the model but not by the label.
            Dark areas are damage such as cracks and peeling paint. On the right they are shown where the model took
            them for dirt.
          </p>
          <div className="overflow-x-auto">
            <img
              src={examples.src}
              width={examples.width}
              height={examples.height}
              loading="lazy"
              alt="Three drone photos of walls, each beside its published dirt label and the model's result"
              className="h-auto w-full min-w-[56rem]"
            />
          </div>
        </Panel>
        <div className="grid items-start gap-4 xl:grid-cols-2">
          <div className="grid gap-4">
            <Results table={tables.soiling} />
            <Results table={tables.shown} />
            <Results table={tables["soiling-elsewhere"]} />
          </div>
          <div className="grid gap-4">
            <Results table={tables.parts} />
            <Results table={tables["parts-elsewhere"]} />
            <Results table={tables.coverage} />
          </div>
        </div>
        <Results table={tables.speed} />
        <Results table={tables.sustained} />
        <Results table={tables.versions} />
        <Results table={tables.steadiness} />
      </div>
    </>
  );
}
