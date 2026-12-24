import type { Region, Report } from "@/generated/report";

type Views = NonNullable<Report["views"]>;

export function percent(share: number, digits = 1): string {
  return `${(share * 100).toFixed(digits)}%`;
}

/** Very small shares keep one more digit, so that a listed area never reads as zero. */
export function areaShare(share: number): string {
  return share < 0.001 ? "<0.1%" : percent(share);
}

export function clock(seconds: number): string {
  const tenths = Math.round(seconds * 10);
  return `${Math.floor(tenths / 600)}:${((tenths % 600) / 10).toFixed(1).padStart(4, "0")}`;
}

/** Photos are counted in the order they were taken, video frames are known by their time. */
export function viewName(views: Views, index: number): string {
  const seconds = views[index]?.seconds ?? null;
  return seconds === null ? `Photo ${index + 1}` : clock(seconds);
}

export function capital(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function describe(region: Region): string {
  return `Area ${region.rank}, ${region.part}, ${areaShare(region.share_of_facade)} of the facade`;
}
