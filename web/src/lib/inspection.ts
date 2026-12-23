import type { Report } from "@/generated/report";
import { type Marks, marksFromMasks } from "@/lib/maps";

export type Address = (path: string) => string;

/** An inspection with every part the board needs. Predictions of single photos carry less. */
export type Plan = Report & Required<Pick<Report, "width" | "height" | "regions" | "views">>;

export type Inspection = { plan: Plan; address: Address; marks: Marks };

const LARGEST_SIDE = 2048; // enough for a screen, and light enough for a phone

function isPlan(report: Report): report is Plan {
  return report.schema_version === "1.0" && [report.width, report.height, report.regions, report.views].every(Boolean);
}

async function mask(address: string, width: number, height: number): Promise<Uint8Array> {
  const response = await fetch(address);
  if (!response.ok) throw new Error(`${address} could not be read (${response.status}).`);
  const picture = await createImageBitmap(await response.blob(), { colorSpaceConversion: "none" });
  const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This browser cannot read the map's pixels.");
  // Class numbers must not be blended with their neighbours.
  context.imageSmoothingEnabled = false;
  context.drawImage(picture, 0, 0, width, height);
  const { data } = context.getImageData(0, 0, width, height);
  return Uint8Array.from({ length: width * height }, (_, i) => data[i * 4]!);
}

export async function openInspection(address: Address): Promise<Inspection> {
  const response = await fetch(address("inspection.json"));
  if (!response.ok) throw new Error("The inspection could not be found.");
  const report = (await response.json()) as Report;
  if (!isPlan(report)) throw new Error("This inspection.json was not written by facadeseg-rt inspect 0.1 or later.");
  const scale = Math.min(1, LARGEST_SIDE / Math.max(report.width, report.height));
  const [width, height] = [report.width, report.height].map((side) => Math.max(1, Math.round(side * scale))) as [
    number,
    number,
  ];
  const [parts, soiling, likelihood] = await Promise.all(
    ["map_parts.png", "map_soiling.png", "map_heat.png"].map((name) => mask(address(name), width, height)),
  );
  return { plan: report, address, marks: marksFromMasks(width, height, parts!, soiling!, likelihood!) };
}

/** Serves the files of a chosen folder from memory. Nothing leaves the computer. */
export function folderAddress(files: Iterable<File>): Address {
  const links = new Map<string, string>();
  for (const file of files) {
    const path = file.webkitRelativePath.split("/").slice(1).join("/") || file.name;
    links.set(path, URL.createObjectURL(file));
  }
  if (!links.has("inspection.json")) {
    throw new Error("This folder has no inspection.json. Choose the folder that facadeseg-rt inspect wrote.");
  }
  return (path) => links.get(path) ?? path;
}
