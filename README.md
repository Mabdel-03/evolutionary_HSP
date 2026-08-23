# h_evolution v3 — my working copy

My own editable copy of **"The Structure That Survives"**
(Liu Ziyin, Isaac Chuang, Tomaso Poggio — arXiv:2505.02248).

## Public link

### <https://54.160.228.98/mahmoud/evo-sim/>

Live and publicly reachable. The browser will warn once about the certificate —
the site uses a self-signed cert (see below); click through it.

| | |
|---|---|
| Published file | `/home/ec2-user/website/public/mahmoud/evo-sim/index.html` |
| Publish command | `./deploy.sh` (from this directory) |
| First published | 2026-08-19 |

There is **no login in front of it** — anyone with the URL can open it. It is not
linked from anywhere on the site, but it is not secret either.

### The original, for comparison

| | |
|---|---|
| Source file | `/home/ec2-user/website/public/h_evolution/v3/index.html` |
| Served at | <https://54.160.228.98/h_evolution/v3/> |
| Copied on | 2026-08-19 (md5 `c0fac739b752b84f629577fdca8442fd`) |

`deploy.sh` only ever writes into `public/mahmoud/evo-sim/`. The original is
never touched.

## How it is served

Content is static, so publishing is a file copy — no route to add, no restart.

```
:443  (0.0.0.0)      xray  —  unit: xray.service
                     /usr/local/bin/xray run -config /usr/local/etc/xray/config.json
                     config.json: inbound 443 → "dest": "127.0.0.1:8444"
   │
   ▼
:8444 (127.0.0.1)    node /home/ec2-user/website/server.js
                     unit: lab-website.service ("Zing Lab Website")
                     HTTPS via self-signed cert (server.js:47-52)
   │
   ▼
                     express.static(path.join(__dirname,"public"))   server.js:648
   │
   ▼
                     public/mahmoud/evo-sim/index.html
```

Port **80** is the same node process: loopback callbacks are served plain, every
external client gets a `301` to HTTPS (`server.js:1483-1490`).

Relevant values in `/home/ec2-user/website/.env`:

```
PORT=80
HTTPS_PORT=8444
HTTPS_BIND=127.0.0.1
```

**No route is needed for a new page.** Anything dropped under `public/` is served
at the matching path by the generic `express.static` mount at `server.js:648`,
with no auth middleware in front of it.

**Edits appear on reload.** That mount sets `Cache-Control: no-cache, no-store,
must-revalidate` on `.html`, so a fresh `./deploy.sh` is visible immediately —
no cache-busting needed.

### TLS

Self-signed, which is why browsers warn:

| | |
|---|---|
| Cert / key | `/home/ec2-user/.tls/selfsigned.crt` / `.key` |
| Subject | `CN=54.160.228.98` (self-issued) |
| Expires | 2036-08-01 |

`server.js` enables HTTPS only if both files exist, else falls back to plain HTTP.

### Restarting the site

Not needed to publish content — only for changes to `server.js` itself:

```bash
systemctl --user restart lab-website
systemctl --user status lab-website
journalctl --user -u lab-website -n 50
```

## Publishing my edits

```bash
./deploy.sh                # build -> test gate -> publish -> md5-verify
./deploy.sh --skip-tests   # doc-only tweaks
```

Builds the single-file page (`dist/index.html`), runs the replay/invariant test
suite as a publish gate, copies the built page (and `results-site/index.html`
when one exists) to the published path, then fetches each live URL and compares
checksums, failing loudly on any mismatch.

## Previewing before publishing

```bash
./serve.sh          # port 8090
./serve.sh 8095     # or pick another
```

Port 8090 is localhost-only, so from my laptop:

```bash
ssh -L 8090:localhost:8090 ec2-user@54.160.228.98
```

then open <http://localhost:8090/>.

## What it is

The **deployed artifact** is still one self-contained file — but it is now
*built* from modular source. The simulation core lives in `src/core/*.js`
(plain ES modules, no bundler, no `node_modules`, zero npm dependencies);
`index.html` holds the CSS, markup, and UI code, importing the core via
`<script type="module">`. `tools/build-page.mjs` inlines the import graph back
into `dist/index.html` — one file, same shape as the original — and that is
what `deploy.sh` publishes.

Why: the same core modules run headless under Node for the synaptic
learning-rule sweep (see `synaptic_learning_rules_implementation_spec.md`),
so the browser page and the sweep runner can never drift apart.

| Where | Contents |
|---|---|
| `index.html` | CSS + markup + UI code (module page, served as-is by `serve.sh`) |
| `src/core/*.js` | the simulation core, moved **verbatim** from the pristine page |
| `dist/index.html` | built single-file page — the deployed artifact (gitignored) |
| `tests/` | `npm test` — bit-exact replay gates against the pristine `upstream-v3` tag |

The extraction is certified by a replay suite: 1,080 stored lifetimes plus full
evolution generations reproduce **bit-exactly** (`tests/legacyReplay.test.js`,
fixtures generated from the pristine tag), for the modular core, the built
dist core, and the page in a real browser (identical fixed-seed champion
trajectories, throughput parity).

Local dev: `./serve.sh` serves the module page directly (the page no longer
works from `file://` — ES-module CORS); `npm test` runs the suite (Node ≥ 22).

## Local preview vs. the published page

Two things differ when serving from `./serve.sh` rather than the real site.
Both are cosmetic — the simulation itself is fully functional either way.

**1. The GPU bar reads unavailable.** The page probes `/api/hevo/gpu/status`,
which on the live site is `routes/hevo-gpu.js` submitting Slurm jobs to MIT
Engaging. A plain static server has no such route, so the probe fails and the
page falls back to running client-side — the designed behavior, not a bug:

> THE PAGE MUST WORK WITHOUT IT. ... The GPU is an accelerator, never a dependency.

Worth noting the *published* copy gets the same fallback, because the endpoint
answers `{"available":false,"reason":"GPU offload is limited to the owner's
account"}` — the accelerator only ever covered the multi-hundred-seed sweeps and
was gated to the cluster account owner. Interactive runs were always in-browser.

**2. Site-absolute links dead-end locally.** There are 8 of them, and they only
resolve once published:

| Target | Count | Lines |
|---|---|---|
| `/h_evolution/v2` | 5 | 186, 493, 3417, 3454, 3469 |
| `/h_evolution` | 2 | 187, 494 |
| `/` | 1 | 188 |

Lines 186–188 are the header nav; the rest are inline references in the prose.
The arXiv link is external and works everywhere.

## Tracking my changes

Commit 1 is the pristine copy, tagged `upstream-v3`.

```bash
git diff upstream-v3            # exactly what I changed vs the original
git diff upstream-v3 --stat
git restore --source=upstream-v3 index.html   # start over
```

To see whether upstream has since moved on:

```bash
diff <(git show upstream-v3:index.html) \
     /home/ec2-user/website/public/h_evolution/v3/index.html
```
