import classes from "@/generated/classes.json";
import type { ModelInfo } from "@/generated/modelinfo";

/** One value per pixel, row by row, as the model returns them. */
export type Maps = {
  width: number;
  height: number;
  part: Uint8Array;
  confidence: Float32Array;
  soiling: Float32Array;
};

/** What is drawn over a photo or a facade map. `likelihood` runs from 0 to 255. */
export type Marks = {
  width: number;
  height: number;
  part: Uint8Array;
  state: Uint8Array;
  likelihood: Uint8Array;
};

export const CLEAN = 0;
export const SOILED = 1;
export const UNSURE = 2;
export const NOT_JUDGED = 255;

export const LAYERS = ["photo", "dirt", "likelihood", "parts"] as const;
export type Layer = (typeof LAYERS)[number];

const judged = new Set(classes.parts.filter((part) => part.judged_for_dirt).map((part) => part.id));

export function isJudged(part: number): boolean {
  return judged.has(part);
}

/** Dirt between the two thresholds, or on a surface the model is unsure of, is left to a person. */
export function marksOf(maps: Maps, info: ModelInfo): Marks {
  const { width, height, part, confidence, soiling } = maps;
  const [soiledAbove, cleanBelow, sure] = [info.soiled_above, info.clean_below, info.min_confidence].map(
    Math.fround,
  ) as [number, number, number];
  const state = new Uint8Array(part.length).fill(NOT_JUDGED);
  const likelihood = new Uint8Array(part.length);
  for (let i = 0; i < part.length; i++) {
    if (!judged.has(part[i]!)) continue;
    const score = soiling[i]!;
    likelihood[i] = Math.round(score * 255);
    state[i] = confidence[i]! >= sure && score >= soiledAbove ? SOILED : score >= cleanBelow ? UNSURE : CLEAN;
  }
  return { width, height, part, state, likelihood };
}

/** Rebuilds the marks from the three mask files of an inspection. */
export function marksFromMasks(
  width: number,
  height: number,
  part: Uint8Array,
  soiling: Uint8Array,
  likelihood: Uint8Array,
): Marks {
  const state = soiling.map((value, i) => (!judged.has(part[i]!) ? NOT_JUDGED : value === 255 ? UNSURE : value));
  return { width, height, part, state, likelihood };
}

type Colour = readonly [number, number, number];

function rgb(hex: string): Colour {
  const value = Number.parseInt(hex.slice(1), 16);
  return [value >> 16, (value >> 8) & 255, value & 255];
}

const partColours = new Map(classes.parts.map((part) => [part.id, rgb(part.colour)]));
const [soiledColour, unsureColour] = [SOILED, NOT_JUDGED].map((id) =>
  rgb(classes.soiling.find((entry) => entry.id === id)!.colour!),
) as [Colour, Colour];

/** Colours of one layer, with transparency, ready to be drawn over the photo. */
export function paint(marks: Marks, layer: Layer): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(marks.part.length * 4);
  const put = (i: number, colour: Colour, alpha: number) => {
    out.set(colour, i * 4);
    out[i * 4 + 3] = alpha;
  };
  for (let i = 0; i < marks.part.length; i++) {
    if (layer === "parts") {
      const value = marks.part[i]!;
      put(i, partColours.get(value)!, value === 0 ? 200 : 150);
    } else if (layer === "likelihood") {
      if (marks.state[i] !== NOT_JUDGED) put(i, soiledColour, Math.round(marks.likelihood[i]! * 0.9));
    } else if (layer === "dirt") {
      if (marks.state[i] === SOILED) put(i, soiledColour, 160);
      else if (marks.state[i] === UNSURE) put(i, unsureColour, 120);
    }
  }
  return out;
}
