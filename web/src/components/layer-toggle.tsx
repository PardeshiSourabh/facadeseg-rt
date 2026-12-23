"use client";

import { ToggleGroup } from "radix-ui";
import { LAYERS, type Layer } from "@/lib/maps";

const NAMES: Record<Layer, string> = {
  photo: "Photo",
  dirt: "Dirt",
  likelihood: "Likelihood",
  parts: "Parts",
};

export function LayerToggle({ value, onChange }: { value: Layer; onChange: (layer: Layer) => void }) {
  return (
    <ToggleGroup.Root
      type="single"
      value={value}
      onValueChange={(next) => next && onChange(next as Layer)}
      aria-label="Layer"
      className="flex border border-line"
    >
      {LAYERS.map((layer) => (
        <ToggleGroup.Item
          key={layer}
          value={layer}
          className="border-l border-line px-3 py-1 text-sm transition-colors first:border-l-0 hover:bg-ground data-[state=on]:bg-ink data-[state=on]:text-paper"
        >
          {NAMES[layer]}
        </ToggleGroup.Item>
      ))}
    </ToggleGroup.Root>
  );
}
