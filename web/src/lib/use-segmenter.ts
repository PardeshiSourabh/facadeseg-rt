"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ModelInfo } from "@/generated/modelinfo";
import type { Maps } from "@/lib/maps";
import type { FromWorker, ToWorker } from "@/lib/protocol";
import { asset } from "@/lib/site";

export type ModelState =
  | { status: "loading"; share: number | null }
  | { status: "ready"; info: ModelInfo }
  | { status: "failed"; message: string };

type Outcome = { maps: Maps; milliseconds: number };

/** Loads the model in a worker, so that the page stays responsive while it computes. */
export function useSegmenter() {
  const [model, setModel] = useState<ModelState>({ status: "loading", share: null });
  const worker = useRef<Worker | null>(null);
  const waiting = useRef(new Map<number, { resolve: (value: Outcome) => void; reject: (error: Error) => void }>());

  useEffect(() => {
    const pending = waiting.current;
    const active = new Worker(new URL("./segment.worker.ts", import.meta.url), { type: "module" });
    const send = (message: ToWorker) => active.postMessage(message);
    active.onmessage = ({ data }: MessageEvent<FromWorker>) => {
      if (data.kind === "loading") {
        setModel({ status: "loading", share: data.total ? data.received / data.total : null });
      } else if (data.kind === "ready") {
        setModel({ status: "ready", info: data.info });
      } else if (data.kind === "done") {
        pending.get(data.id)?.resolve({ maps: data.maps, milliseconds: data.milliseconds });
        pending.delete(data.id);
      } else if (data.id === null) {
        setModel({ status: "failed", message: data.message });
      } else {
        pending.get(data.id)?.reject(new Error(data.message));
        pending.delete(data.id);
      }
    };
    active.onerror = () => setModel({ status: "failed", message: "The model could not be started in this browser." });
    send({ kind: "load", base: asset("").replace(/\/$/, "") });
    worker.current = active;
    return () => {
      active.terminate();
      pending.clear();
    };
  }, []);

  const segment = useCallback((photo: ImageBitmap): Promise<Outcome> => {
    const id = performance.now();
    return new Promise((resolve, reject) => {
      if (!worker.current) return reject(new Error("The model is not loaded yet."));
      waiting.current.set(id, { resolve, reject });
      worker.current.postMessage({ kind: "segment", id, photo } satisfies ToWorker, [photo]);
    });
  }, []);

  return { model, segment };
}
