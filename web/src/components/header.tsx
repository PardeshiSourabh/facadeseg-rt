"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { REPOSITORY } from "@/lib/site";

const PAGES = [
  { href: "/", name: "Inspection" },
  { href: "/try/", name: "Try a Photo" },
  { href: "/evidence/", name: "Evidence" },
] as const;

export function Header() {
  const path = usePathname();
  const link = "border-b-2 py-3 transition-colors hover:border-ink";
  return (
    <header className="mb-4 border-b border-line bg-paper">
      <nav aria-label="Main" className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-x-6 px-4">
        <Link href="/" className="py-3 pr-4 text-lg font-semibold">
          FacadeSeg-RT
        </Link>
        {PAGES.map(({ href, name }) => {
          const here = path === href;
          return (
            <Link
              key={href}
              href={href}
              aria-current={here ? "page" : undefined}
              className={`${link} ${here ? "border-ink font-medium" : "border-transparent text-muted"}`}
            >
              {name}
            </Link>
          );
        })}
        <a href={REPOSITORY} className={`${link} border-transparent text-muted sm:ml-auto`}>
          Source Code
        </a>
      </nav>
    </header>
  );
}
