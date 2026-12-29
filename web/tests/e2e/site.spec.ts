import { readFileSync } from "node:fs";
import path from "node:path";
import { type Page, expect, test } from "@playwright/test";
import type { Report } from "@/generated/report";

const WEB_ROOT = path.resolve(import.meta.dirname, "..", "..");
const readJson = (...parts: string[]) => JSON.parse(readFileSync(path.join(WEB_ROOT, ...parts), "utf8"));

// The site must be built with data first: tools/web_assets.py writes what the Python package says about the sample.
const expected: Report = readJson("out", "data", "sample.json");

test.beforeEach(async ({ page, baseURL }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
  page.on("request", (request) => {
    const address = request.url();
    if (!/^(blob|data):/.test(address) && !address.startsWith(baseURL!)) throw new Error(`Outside request: ${address}`);
  });
});

async function sideways(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
}

test("an area chosen in the list is marked on the map and shown in the replay", async ({ page }) => {
  await page.goto("/");
  const list = page.getByRole("region", { name: "Cleaning List" });
  const map = page.getByRole("region", { name: "Facade Map" });
  await list.getByRole("button", { name: /^Area 1,/ }).click();
  await expect(map.getByRole("button", { name: /^Area 1,/ })).toHaveAttribute("aria-pressed", "true");
  const best = await list.getByRole("row").nth(1).getByRole("cell").last().innerText();
  await expect(page.getByRole("region", { name: "Flight Replay" }).getByRole("definition").first()).toHaveText(best);
  await list.getByRole("button", { name: /^Area 1,/ }).click();
  await expect(map.getByRole("button", { name: /^Area 1,/ })).toHaveAttribute("aria-pressed", "false");
  expect(await sideways(page)).toBe(0);
});

test("the replay runs, pauses and answers to the keyboard", async ({ page }) => {
  await page.goto("/");
  const slider = page.getByRole("slider", { name: "View" });
  await slider.focus();
  await page.keyboard.press("End");
  await expect(slider).toHaveAttribute("aria-valuenow", (await slider.getAttribute("aria-valuemax"))!);
  await page.getByRole("button", { name: "Play" }).click();
  await expect(slider).toHaveAttribute("aria-valuenow", "1");
  await page.getByRole("button", { name: "Pause" }).click();
  await expect(page.getByRole("button", { name: "Play" })).toBeVisible();
});

test("changing the layer or the chart does not move the page", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("region", { name: "Cleaning List" }).getByRole("row").nth(1)).toBeVisible();
  const height = () => page.evaluate(() => document.documentElement.scrollHeight);
  const before = await height();
  for (const name of ["Photo", "Likelihood", "Parts", "Dirt"]) {
    await page.getByRole("radio", { name }).click();
    expect(await height()).toBe(before);
  }
  await expect(page.getByRole("table", { name: "Share of the walls" })).toBeHidden();
  await page.getByRole("button", { name: "Table" }).click();
  await expect(page.getByRole("table", { name: "Share of the walls" })).toBeVisible();
  expect(await height()).toBe(before);
});

test("reduced motion keeps the same layout", async ({ page }) => {
  const boxes = async () => {
    await page.goto("/");
    await expect(page.getByRole("region", { name: "Surfaces" })).toBeVisible();
    return page.getByRole("region").evaluateAll((panels) =>
      panels.map((panel) => {
        const { x, y, width, height } = panel.getBoundingClientRect();
        return [x, y, width, height].map(Math.round);
      }),
    );
  };
  const moving = await boxes();
  await page.emulateMedia({ reducedMotion: "reduce" });
  expect(await boxes()).toEqual(moving);
  expect(moving.every(([, , width, height]) => width! > 200 && height! > 100)).toBe(true);
});

test("the browser gives the same answer as the Python package", async ({ page }) => {
  await page.goto("/try/");
  await expect(page.getByRole("status")).toContainText("is ready", { timeout: 60_000 });
  await page.getByRole("button", { name: "Use the Sample" }).click();
  const link = page.getByRole("link", { name: "Download the Report" });
  await expect(link).toBeVisible({ timeout: 60_000 });
  const report: Report = JSON.parse(
    decodeURIComponent((await link.getAttribute("href"))!.split(",").slice(1).join(",")),
  );
  // Each side rounds colours in its own way while resizing, so a few pixels on the edge of an area can differ.
  for (const key of ["facade_share", "assessed_share", "soiled_share", "unsure_share"] as const) {
    expect(Math.abs(report.summary[key]! - expected.summary[key]!), key).toBeLessThan(0.0005);
  }
  expect([report.width, report.height]).toEqual([expected.width, expected.height]);
  // A spot at the smallest size that is listed can fall on either side of it, so only larger areas have to match.
  const large = expected.regions!.filter(({ share_of_facade }) => share_of_facade > 0.001);
  for (const { rank, part, box } of large) {
    const same = report.regions!.filter(
      (r) => r.part === part && r.box.every((v, i) => Math.abs(v - box[i]!) <= 0.01 * expected.width!),
    );
    expect(same.length, `area ${rank}`).toBeGreaterThan(0);
  }
  // With nothing dirty and nothing undecided in the sample, the comparison would prove little.
  expect(large.length).toBeGreaterThan(0);
  expect(expected.summary.soiled_share).toBeGreaterThan(0.02);
  expect(expected.summary.unsure_share).toBeGreaterThan(0.005);
  expect(await sideways(page)).toBe(0);
});

test("the evidence page shows every table and fits the screen", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "Evidence" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Evidence");
  const tables: { title: string }[] = Object.values(readJson("src", "generated", "evidence.json"));
  for (const { title } of tables) await expect(page.getByRole("table", { name: title, exact: true })).toBeVisible();
  expect(await sideways(page)).toBe(0);
});

test("a file that is not a picture gives a clear message", async ({ page }) => {
  await page.goto("/try/");
  await expect(page.getByRole("status")).toContainText("is ready", { timeout: 60_000 });
  await page
    .getByLabel("Choose a Photo")
    .setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("hello") });
  await expect(page.getByRole("alert").filter({ hasText: "notes.txt" })).toContainText("not a picture");
});
