import type { Metadata } from "next";
import { PhotoLab } from "@/components/photo-lab";

export const metadata: Metadata = { title: "Try a Photo" };

export default function Page() {
  return <PhotoLab />;
}
