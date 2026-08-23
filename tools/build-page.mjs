/* Builds dist/index.html — the single self-contained deployable page — by inlining the
 * static import graph of index.html's module script.
 *
 * The transform is a trivial, dependency-free text operation because src modules are
 * lint-constrained (enforced here, loudly) to:
 *   - static relative imports at top of file only: import { a, b } from "./x.js";
 *   - exactly one bottom-line export statement:    export { a, b };
 *   - no `import * as`, no dynamic import(), no re-exports, no default exports.
 *
 * Output shape mirrors the pristine page: one <script> whose content is
 *   "use strict"; <modules in dependency order> <page code>
 * so the same "use strict" .. mkChunker slice markers used by the replay oracle also
 * certify the dist core (tests/buildSmoke.test.js).
 */
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join, resolve } from "node:path";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..");

const IMPORT_RE = /^import\s*\{([^}]*)\}\s*from\s*"(\.[^"]+)";\s*$/;
const EXPORT_RE = /^export\s*\{[^}]*\};\s*$/;

function lint(text, file) {
  if (/import\s*\*/.test(text)) throw new Error(`${file}: 'import * as' is not inlinable`);
  if (/import\s*\(/.test(text)) throw new Error(`${file}: dynamic import() is not inlinable`);
  if (/export\s+(default|function|const|let|class|\*)/.test(text))
    throw new Error(`${file}: only bottom-line 'export { ... };' is allowed`);
}

/** Parse a module: returns {deps: [resolvedPath], body: string} */
function parseModule(path) {
  const text = readFileSync(path, "utf8");
  lint(text, path);
  const deps = [];
  const body = [];
  let exportLines = 0;
  for (const line of text.split("\n")) {
    const m = line.match(IMPORT_RE);
    if (m) { deps.push(resolve(dirname(path), m[2])); continue; }
    if (/^import\b/.test(line)) throw new Error(`${path}: unrecognized import form: ${line}`);
    if (EXPORT_RE.test(line)) { exportLines++; continue; }
    if (/^export\b/.test(line)) throw new Error(`${path}: unrecognized export form: ${line}`);
    body.push(line);
  }
  if (exportLines !== 1) throw new Error(`${path}: expected exactly one export line, found ${exportLines}`);
  return { deps, body: body.join("\n").trim() };
}

export function buildPage({ src = join(REPO, "index.html"), out = join(REPO, "dist", "index.html") } = {}) {
  const lines = readFileSync(src, "utf8").split("\n");
  const open = lines.findIndex((l) => l.trim() === '<script type="module">');
  const close = lines.findIndex((l, i) => i > open && l.trim() === "</script>");
  if (open < 0 || close < 0) throw new Error("module script block not found in page");

  const script = lines.slice(open + 1, close);
  const pageDeps = [];
  const pageBody = [];
  for (const line of script) {
    const m = line.match(IMPORT_RE);
    if (m) { pageDeps.push(resolve(dirname(src), m[2])); continue; }
    if (/^import\b/.test(line)) throw new Error(`page: unrecognized import form: ${line}`);
    pageBody.push(line);
  }
  lint(pageBody.join("\n"), "page code");

  // topological order over the module graph (deps before dependents)
  const order = [];
  const state = new Map(); // path -> "visiting" | "done"
  const modules = new Map(); // path -> parsed
  function visit(path, chain) {
    if (state.get(path) === "done") return;
    if (state.get(path) === "visiting")
      throw new Error(`import cycle: ${[...chain, path].join(" -> ")}`);
    state.set(path, "visiting");
    const mod = modules.get(path) ?? parseModule(path);
    modules.set(path, mod);
    for (const d of mod.deps) visit(d, [...chain, path]);
    state.set(path, "done");
    order.push(path);
  }
  for (const d of pageDeps) visit(d, ["page"]);

  // top-level name-collision guard across all inlined scopes
  const declRe = /^(?:function\*?|const|let|class)\s+([A-Za-z_$][\w$]*)/;
  const seen = new Map();
  const declsOf = (text, label) => {
    for (const line of text.split("\n")) {
      const m = line.match(declRe);
      if (!m) continue;
      if (seen.has(m[1])) throw new Error(`top-level name collision: '${m[1]}' in ${label} and ${seen.get(m[1])}`);
      seen.set(m[1], label);
    }
  };
  for (const p of order) declsOf(modules.get(p).body, p);
  declsOf(pageBody.join("\n"), "page code");

  const inlined = [
    '"use strict";',
    ...order.map((p) => `/* ── inlined: ${p.slice(REPO.length + 1)} ── */\n${modules.get(p).body}`),
    pageBody.join("\n"),
  ].join("\n");

  const outHtml = [
    ...lines.slice(0, open),
    "<script>",
    inlined,
    "</script>",
    ...lines.slice(close + 1),
  ].join("\n");

  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, outHtml);
  return { out, moduleCount: order.length, bytes: outHtml.length };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const r = buildPage();
  console.log(`built ${r.out}: ${r.moduleCount} modules inlined, ${r.bytes} bytes`);
}
