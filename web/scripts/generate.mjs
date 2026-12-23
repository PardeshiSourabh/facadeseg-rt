// Types and class lists come from the Python package, so that both sides share one definition.
import { cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { compile } from "json-schema-to-typescript";

const web = new URL("../", import.meta.url);
const schemas = new URL("../src/facadeseg_rt/schema/", web);
const generated = new URL("src/generated/", web);
const runtime = new URL("node_modules/onnxruntime-web/dist/", web);

await mkdir(generated, { recursive: true });
await mkdir(new URL("public/ort/", web), { recursive: true });

for (const [file, name] of [
  ["report-1.0.json", "Report"],
  ["model-1.0.json", "ModelInfo"],
]) {
  const schema = JSON.parse(await readFile(new URL(file, schemas), "utf8"));
  schema.title = name;
  const text = await compile(schema, name, { bannerComment: "", additionalProperties: false });
  await writeFile(new URL(`${name.toLowerCase()}.ts`, generated), text);
}
await cp(new URL("classes-1.0.json", schemas), new URL("classes.json", generated));
// The runtime is served from this site, so that opening a photo contacts no other server.
await cp(new URL("ort-wasm-simd-threaded.wasm", runtime), new URL("public/ort/ort-wasm-simd-threaded.wasm", web));
