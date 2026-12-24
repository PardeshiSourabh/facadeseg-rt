import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import type { ModelInfo } from "@/generated/modelinfo";
import { buildReport } from "@/lib/report";

const shared = JSON.parse(readFileSync(new URL("../../tests/fixtures/report.json", import.meta.url), "utf8"));

function bytes(name: "part" | "confidence" | "soiling"): Uint8Array {
  return new Uint8Array(Buffer.from(shared[name], "base64"));
}

test("the browser writes the same report as the Python package", () => {
  const { report } = buildReport(
    "shared.jpg",
    {
      width: shared.width,
      height: shared.height,
      part: bytes("part"),
      confidence: Float32Array.from(bytes("confidence"), (value) => value / 255),
      soiling: Float32Array.from(bytes("soiling"), (value) => value / 255),
    },
    shared.info as ModelInfo,
    { width: shared.report.width, height: shared.report.height },
  );
  const { regions, ...rest } = report;
  const { regions: wanted, ...wantedRest } = shared.report;
  expect(rest).toEqual(wantedRest);
  expect(regions).toHaveLength(wanted.length);
  regions!.forEach((region, i) => {
    expect(region).toEqual({
      ...wanted[i],
      soiling: expect.closeTo(wanted[i].soiling, 3),
      priority: expect.closeTo(wanted[i].priority, 5),
    });
  });
});
