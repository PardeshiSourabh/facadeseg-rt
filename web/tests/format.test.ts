import { expect, test } from "vitest";
import { areaShare, clock, viewName } from "@/lib/format";

test("times never show sixty seconds", () => {
  expect(clock(0)).toBe("0:00.0");
  expect(clock(59.96)).toBe("1:00.0");
  expect(clock(605.25)).toBe("10:05.3");
});

test("a listed area never reads as zero", () => {
  expect(areaShare(0.0004)).toBe("<0.1%");
  expect(areaShare(0.0123)).toBe("1.2%");
});

test("photos are counted and video frames show their time", () => {
  const view = { image: "", soiled_share: 0, unsure_share: 0, outline: null };
  const photos = ["a.jpg", "b.jpg"].map((name) => ({ ...view, name, seconds: null }));
  expect(viewName(photos, 1)).toBe("Photo 2");
  expect(viewName([{ ...view, name: "2.00s", seconds: 2 }], 0)).toBe("0:02.0");
});
