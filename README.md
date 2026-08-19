# h_evolution v3 — local working copy

My own editable copy of **"The Structure That Survives"**
(Liu Ziyin, Isaac Chuang, Tomaso Poggio — arXiv:2505.02248).

Upstream original, still untouched and still live:

| | |
|---|---|
| Source file | `/home/ec2-user/website/public/h_evolution/v3/index.html` |
| Served at | `https://54.160.228.98/h_evolution/v3/` |
| Copied on | 2026-08-19 (upstream md5 `c0fac739b752b84f629577fdca8442fd`) |

Nothing here writes back to the live site. Editing `index.html` in this
directory has no effect on the served page.

## Published at

<https://54.160.228.98/mahmoud/evo-sim/>

Publish edits with `./deploy.sh` — it copies `index.html` into
`/home/ec2-user/website/public/mahmoud/evo-sim/` and verifies the live URL
returns matching content. The site serves `public/` statically, so there is no
restart and no route to change. The original `/h_evolution/v3/` is never touched.

On the live site the GPU bar and all three nav links work normally, since the
copy is served by the same server as the original.

## Preview

```bash
./serve.sh          # port 8090
./serve.sh 8095     # or pick another
```

Port 8090 is only open to localhost through the firewall, so from your laptop:

```bash
ssh -L 8090:localhost:8090 ec2-user@54.160.228.98
```

then open <http://localhost:8090/>.

## What it is

One self-contained 3,520-line file. No build step, no bundler, no
`node_modules`. Reload the browser to see an edit.

| Lines | Contents |
|---|---|
| 7–167 | `<style>` — all CSS, incl. the light/dark theme vars |
| 169–506 | body markup — the section scaffolding |
| 507–3518 | `<script>` — the entire simulation |

## Two things that behave differently outside the real site

**1. The GPU bar will say unavailable.** The page probes `/api/hevo/gpu/status`,
which on the live site is `routes/hevo-gpu.js` submitting Slurm jobs to MIT
Engaging. A plain static server has no such route, so the probe fails and the
page silently falls back to running client-side — which is the designed
behavior, not a bug. Upstream's own comment:

> THE PAGE MUST WORK WITHOUT IT. ... The GPU is an accelerator, never a dependency.

The accelerator only ever covered the multi-hundred-seed sweeps, and it was
gated to the cluster account owner regardless. Every interactive run was always
local to the browser. **The simulation is fully functional here.**

**2. Three nav links dead-end** (they're absolute paths into the live site):
`/h_evolution/v2`, `/h_evolution`, `/`. The arXiv link works. See `index.html`
lines 185–188 if you want to repoint or drop them.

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
