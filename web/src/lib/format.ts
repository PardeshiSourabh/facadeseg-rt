import type { Region } from "@/generated/report";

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

/** Photos are known by their file name, video frames by their time. */
export function viewName(view: { name: string; seconds: number | null }): string {
  return view.seconds === null ? view.name : clock(view.seconds);
}

export function capital(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function describe(region: Region): string {
  return `Area ${region.rank}, ${region.part}, ${areaShare(region.share_of_facade)} of the facade`;
}
