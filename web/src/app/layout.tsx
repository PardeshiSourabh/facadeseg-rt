import type { Metadata, Viewport } from "next";
import { IBM_Plex_Sans } from "next/font/google";
import type { ReactNode } from "react";
import { Header } from "@/components/header";
import "./globals.css";

const plex = IBM_Plex_Sans({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-plex" });

export const metadata: Metadata = {
  title: { default: "FacadeSeg-RT", template: "%s | FacadeSeg-RT" },
  description: "Finds the parts of a building facade and shows where the walls and doors are dirty.",
};

export const viewport: Viewport = { width: "device-width", initialScale: 1 };

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={plex.variable}>
      <body className="font-sans antialiased">
        <Header />
        <main className="mx-auto max-w-[1600px] px-4 pb-10">{children}</main>
      </body>
    </html>
  );
}
