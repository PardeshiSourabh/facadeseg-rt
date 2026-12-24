import { expect, test } from "vitest";
import { resize } from "@/lib/resize";

/** A picture in shades of grey, given row by row. */
function picture(rows: number[][]): ImageData {
  const data = new Uint8ClampedArray(rows.flat().flatMap((value) => [value, value, value, 255]));
  return { data, width: rows[0]!.length, height: rows.length, colorSpace: "srgb" } as ImageData;
}

test("a smaller photo averages all pixels it is made of", () => {
  const small = resize(
    picture([
      [0, 100, 200],
      [100, 200, 0],
    ]),
    1,
    1,
  );
  expect([...small]).toEqual([100, 100, 100]);
  // One and a half old pixels for every new one.
  expect([...resize(picture([[90, 60, 0]]), 2, 1).slice(0, 2)]).toEqual([80, 20]);
});

test("a larger photo is interpolated and keeps its outer colours", () => {
  const large = resize(
    picture([
      [0, 100],
      [0, 100],
    ]),
    4,
    4,
  );
  expect([...large.slice(0, 4)]).toEqual([0, 25, 75, 100]);
  expect([...large.slice(12, 16)]).toEqual([0, 25, 75, 100]);
});
