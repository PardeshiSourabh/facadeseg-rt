import classes from "@/generated/classes.json";
import type { ModelInfo } from "@/generated/modelinfo";
import type { Region, Report } from "@/generated/report";
import { type Maps, type Marks, SOILED, UNSURE, marksOf } from "@/lib/maps";

// Mirrors report.py. Both are tested against tests/fixtures/report.json.
const SMALLEST_REGION = 0.0002;
const MOST_REGIONS = 200;

function round(value: number, digits: number): number {
  return Number(value.toFixed(digits));
}

function count(length: number, holds: (i: number) => boolean): number {
  let total = 0;
  for (let i = 0; i < length; i++) if (holds(i)) total++;
  return total;
}

type Size = { width: number; height: number };

/** Places are given in pixels of the photo, which is larger or smaller than the maps. */
export function buildReport(
  source: string,
  maps: Maps,
  info: ModelInfo,
  photo: Size,
): { report: Report; marks: Marks } {
  const marks = marksOf(maps, info);
  const { part, state } = marks;
  const pixels = part.length;
  const facadeParts = classes.parts.filter((entry) => entry.facade);
  const facadeIds = new Set(facadeParts.map((entry) => entry.id));
  const facade = Math.max(
    count(pixels, (i) => facadeIds.has(part[i]!)),
    1,
  );
  const share = (of: number, among: number) => round(of / Math.max(among, 1), 4);

  const surfaces = facadeParts.map((entry) => {
    const inside = (i: number) => part[i] === entry.id;
    const area = count(pixels, inside);
    const with_ = (wanted: number) => count(pixels, (i) => inside(i) && state[i] === wanted);
    return { entry, area, soiled: with_(SOILED), unsure: with_(UNSURE) };
  });
  const judged = surfaces.filter((surface) => surface.entry.judged_for_dirt);
  const sum = (key: "area" | "soiled" | "unsure") => judged.reduce((total, surface) => total + surface[key], 0);
  const assessed = Math.max(sum("area"), 1);

  return {
    marks,
    report: {
      schema_version: "1.0",
      source,
      width: photo.width,
      height: photo.height,
      model: { version: info.version, track: info.track, licence: info.licence },
      thresholds: {
        soiled_above: info.soiled_above,
        clean_below: info.clean_below,
        min_confidence: info.min_confidence,
      },
      summary: {
        facade_share: share(
          count(pixels, (i) => facadeIds.has(part[i]!)),
          pixels,
        ),
        assessed_share: share(sum("area"), facade),
        soiled_share: share(sum("soiled"), assessed),
        unsure_share: share(sum("unsure"), assessed),
        by_part: Object.fromEntries(
          surfaces
            .filter((surface) => surface.area > 0)
            .map(({ entry, area, soiled, unsure }) => [
              entry.name,
              {
                share_of_facade: share(area, facade),
                soiled_share: entry.judged_for_dirt ? share(soiled, area) : null,
                unsure_share: entry.judged_for_dirt ? share(unsure, area) : null,
              },
            ]),
        ),
      },
      regions: listRegions(maps, marks, facade, photo),
    },
  };
}

function scaledBox([left, top, right, bottom]: number[], across: number, down: number): Region["box"] {
  const [x, y] = [Math.floor(left! * across), Math.floor(top! * down)];
  return [x, y, Math.ceil(right! * across) - x, Math.ceil(bottom! * down) - y];
}

function listRegions(maps: Maps, marks: Marks, facade: number, photo: Size): Region[] {
  const { width, height } = maps;
  const [across, down] = [photo.width / width, photo.height / height];
  const found: (Omit<Region, "rank" | "priority"> & { exact: number })[] = [];
  const smallest = Math.max(4, SMALLEST_REGION * facade);
  for (const entry of classes.parts.filter((candidate) => candidate.judged_for_dirt)) {
    const open = Uint8Array.from(marks.state, (state, i) => (state === SOILED && marks.part[i] === entry.id ? 1 : 0));
    for (let start = 0; start < open.length; start++) {
      if (!open[start]) continue;
      // Flood fill over all eight neighbours.
      const stack = [start];
      open[start] = 0;
      let [area, sum, left, right, top, bottom] = [0, 0, width, 0, height, 0];
      while (stack.length) {
        const at = stack.pop()!;
        const x = at % width;
        const y = (at - x) / width;
        area++;
        sum += maps.soiling[at]!;
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
        for (let ny = Math.max(0, y - 1); ny <= Math.min(height - 1, y + 1); ny++) {
          for (let nx = Math.max(0, x - 1); nx <= Math.min(width - 1, x + 1); nx++) {
            const next = ny * width + nx;
            if (open[next]) {
              open[next] = 0;
              stack.push(next);
            }
          }
        }
      }
      if (area >= smallest) {
        found.push({
          part: entry.name as Region["part"],
          box: scaledBox([left, top, right + 1, bottom + 1], across, down),
          area_px: Math.max(Math.round(area * across * down), 1),
          share_of_facade: round(area / facade, 5),
          soiling: round(sum / area, 3),
          exact: sum / facade,
        });
      }
    }
  }
  return found
    .sort((a, b) => b.exact - a.exact)
    .slice(0, MOST_REGIONS)
    .map(({ exact, ...region }, index) => ({ rank: index + 1, ...region, priority: round(exact, 5) }));
}
