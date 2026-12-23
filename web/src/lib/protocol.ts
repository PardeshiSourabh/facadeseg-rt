import type { ModelInfo } from "@/generated/modelinfo";
import type { Maps } from "@/lib/maps";

/** Messages between the page and the worker that runs the model. */
export type ToWorker = { kind: "load"; base: string } | { kind: "segment"; id: number; photo: ImageBitmap };

export type FromWorker =
  | { kind: "loading"; received: number; total: number }
  | { kind: "ready"; info: ModelInfo }
  | { kind: "done"; id: number; maps: Maps; milliseconds: number }
  | { kind: "failed"; id: number | null; message: string };
