import type { NextConfig } from "next";

// Set when the site is not served from the root of its domain, for example "/facadeseg-rt".
const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

const config: NextConfig = {
  output: "export",
  basePath,
  trailingSlash: true,
  reactStrictMode: true,
};

export default config;
