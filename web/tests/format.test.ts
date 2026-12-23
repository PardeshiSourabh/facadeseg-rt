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

test("photos keep their name and video frames show their time", () => {
  expect(viewName({ name: "a.jpg", seconds: null })).toBe("a.jpg");
  expect(viewName({ name: "2.00s", seconds: 2 })).toBe("0:02.0");
});
