import coreWebVitals from "eslint-config-next/core-web-vitals";
import typescript from "eslint-config-next/typescript";

const config = [
  { ignores: [".next/", "out/", "public/", "src/generated/", "next-env.d.ts"] },
  ...coreWebVitals,
  ...typescript,
  {
    rules: {
      // Pictures are inspection files read at run time, which the image optimiser cannot handle.
      "@next/next/no-img-element": "off",
      "@typescript-eslint/consistent-type-definitions": ["error", "type"],
    },
  },
];

export default config;
