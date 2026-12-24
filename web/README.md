# Website

A static site with three pages: an example inspection, a page that runs the model on your own photo, and the
evidence behind the numbers. The model runs inside the browser, so photos are never uploaded and there is no
server to look after.

## Build It

You need Node 22 and a [development install](../docs/training.md#set-up) of the Python package. The first command
fills the site with a model, an example inspection of a video or a folder of photos, and a sample photo:

```sh
uv run python tools/web_assets.py --weights facadeseg-rt.onnx --inspect flight.mp4 --photo wall.jpg
cd web
npm ci
npm run build
```

The finished site is in `web/out`, and any web server for plain files can serve it. Set `NEXT_PUBLIC_BASE_PATH`
before building if it will not be at the root of its domain. `npm run dev` starts it with live reloading.

## Check It

```sh
npm run lint && npm run types && npm test && npm run e2e
```

`npm run e2e` also opens the sample photo in a real browser and compares the answer with the Python package.

Types, class lists and results tables are generated from the rest of the repository by `scripts/generate.mjs`.
Nothing is typed in twice.
