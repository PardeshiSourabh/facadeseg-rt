import type { ReactNode } from "react";

type Props = { title: string; aside?: ReactNode; className?: string; children: ReactNode };

export function Panel({ title, aside, className = "", children }: Props) {
  return (
    <section aria-label={title} className={`flex min-w-0 flex-col border border-line bg-paper ${className}`}>
      <div className="flex min-h-12 flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-line px-3 py-2">
        <h2 className="font-semibold">{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  );
}
