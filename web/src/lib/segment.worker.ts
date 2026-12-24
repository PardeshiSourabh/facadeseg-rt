import * as ort from "onnxruntime-web/wasm";
import type { ModelInfo } from "@/generated/modelinfo";
import type { FromWorker, ToWorker } from "@/lib/protocol";
import { resize } from "@/lib/resize";

const STRIDE = 32;
const LARGEST = 4096; // older iPhones and iPads cannot read a larger canvas
let session: ort.InferenceSession | undefined;
let info: ModelInfo | undefined;

function tell(message: FromWorker, transfer: Transferable[] = []) {
  self.postMessage(message, { transfer });
}

async function download(address: string): Promise<Uint8Array> {
  const response = await fetch(address);
  if (!response.ok || !response.body) throw new Error(`The model could not be downloaded (${response.status}).`);
  const total = Number(response.headers.get("content-length") ?? 0);
  const pieces: Uint8Array[] = [];
  let received = 0;
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    pieces.push(value);
    received += value.length;
    tell({ kind: "loading", received, total });
  }
  const whole = new Uint8Array(received);
  let at = 0;
  for (const piece of pieces) {
    whole.set(piece, at);
    at += piece.length;
  }
  return whole;
}

async function load(base: string) {
  // One thread works on every host. More threads need special headers that static hosts rarely send.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { wasm: `${base}/ort/ort-wasm-simd-threaded.wasm` };
  const [facts, weights] = await Promise.all([
    fetch(`${base}/data/model.json`).then((response) => response.json() as Promise<ModelInfo>),
    download(`${base}/data/model.onnx`),
  ]);
  session = await ort.InferenceSession.create(weights, { executionProviders: ["wasm"] });
  info = facts;
  tell({ kind: "ready", info });
}

function pixels(photo: ImageBitmap, side: number): { tensor: Float32Array; width: number; height: number } {
  const scale = side / Math.max(photo.width, photo.height);
  const fit = (length: number) => Math.max(STRIDE, Math.round((length * scale) / STRIDE) * STRIDE);
  const [width, height] = [fit(photo.width), fit(photo.height)];
  const held = Math.min(1, LARGEST / Math.max(photo.width, photo.height));
  const [wide, high] = [Math.round(photo.width * held), Math.round(photo.height * held)];
  const context = new OffscreenCanvas(wide, high).getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This browser cannot read the photo's pixels.");
  context.imageSmoothingQuality = "high";
  context.drawImage(photo, 0, 0, wide, high);
  return { tensor: resize(context.getImageData(0, 0, wide, high), width, height), width, height };
}

async function segment(id: number, photo: ImageBitmap) {
  if (!session || !info) throw new Error("The model is not loaded yet.");
  const started = performance.now();
  const { tensor, width, height } = pixels(photo, info.side);
  photo.close();
  const out = await session.run({ image: new ort.Tensor("float32", tensor, [1, 3, height, width]) });
  const maps = {
    width,
    height,
    part: out.part!.data as Uint8Array<ArrayBuffer>,
    confidence: out.confidence!.data as Float32Array<ArrayBuffer>,
    soiling: out.soiling!.data as Float32Array<ArrayBuffer>,
  };
  tell({ kind: "done", id, maps, milliseconds: performance.now() - started }, [
    maps.part.buffer,
    maps.confidence.buffer,
    maps.soiling.buffer,
  ]);
}

self.onmessage = async ({ data }: MessageEvent<ToWorker>) => {
  try {
    if (data.kind === "load") await load(data.base);
    else await segment(data.id, data.photo);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    tell({ kind: "failed", id: data.kind === "segment" ? data.id : null, message });
  }
};
