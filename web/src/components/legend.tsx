import classes from "@/generated/classes.json";
import type { Layer } from "@/lib/maps";
import { capital } from "@/lib/format";

const PART_NAMES: Record<string, string> = { background: "Surroundings", obstruction: "In the Way" };

function Key({ colour, text }: { colour: string; text: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span aria-hidden className="size-3 shrink-0 border border-ink/30" style={{ background: colour }} />
      {text}
    </span>
  );
}

const CONTENT: Record<Layer, React.ReactNode> = {
  photo: "No marks are drawn on this layer.",
  dirt: (
    <>
      <Key colour="var(--color-dirty)" text="Dirty" />
      <Key colour="var(--color-check)" text="Needs a Closer Look" />
    </>
  ),
  likelihood: (
    <>
      <span>Looks clean</span>
      <span
        aria-hidden
        className="h-3 w-28 border border-ink/30"
        style={{ background: "linear-gradient(to right, transparent, var(--color-dirty))" }}
      />
      <span>Looks dirty</span>
    </>
  ),
  parts: classes.parts.map((part) => (
    <Key key={part.id} colour={part.colour} text={PART_NAMES[part.name] ?? capital(part.name)} />
  )),
};

/** Every legend is laid out at once in one grid cell, so that switching layers never moves the page. */
export function Legend({ layer }: { layer: Layer }) {
  return (
    <div className="grid border-t border-line px-3 py-2 text-sm text-muted">
      {(Object.keys(CONTENT) as Layer[]).map((name) => (
        <div
          key={name}
          aria-hidden={name !== layer}
          className={`flex flex-wrap items-center gap-x-4 gap-y-1 [grid-area:1/1] ${name === layer ? "" : "invisible"}`}
        >
          {CONTENT[name]}
        </div>
      ))}
    </div>
  );
}
