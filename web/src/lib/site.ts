/** Address of a file served by this site, also when the site lives below the root of its domain. */
export function asset(path: string): string {
  return `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}/${path}`;
}

export const REPOSITORY = "https://github.com/PardeshiSourabh/facadeseg-rt";
