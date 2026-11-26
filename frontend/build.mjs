import { mkdir, readFile, writeFile } from "node:fs/promises";

const configuredOrigin = process.env.MADHUJAY_API_BASE?.trim();
if (!configuredOrigin) {
  throw new Error("Set MADHUJAY_API_BASE to the Railway HTTPS base URL.");
}
const api = new URL(configuredOrigin);
if (
  api.protocol !== "https:" || api.pathname !== "/" || api.search ||
  api.hash || api.username || api.password
) {
  throw new Error("MADHUJAY_API_BASE must be an HTTPS origin with no path or credentials.");
}

const source = new URL("./index.html", import.meta.url);
const output = new URL("./dist/", import.meta.url);
const html = await readFile(source, "utf8");
const config = `<script>window.MADHUJAY_API_BASE = ${JSON.stringify(api.origin)};</script>`;
await mkdir(output, { recursive: true });
await writeFile(new URL("index.html", output), html.replace("</head>", () => `${config}\n</head>`));
