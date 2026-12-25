# How the evolutionary simulation works

An explanation of what [`index.html`](index.html) actually does. The simulation is
lines 507–3518 of that file; the rest is CSS and markup. Line references below point
into it.

Companion to [README.md](README.md), which covers how the page is served and published
rather than what it computes.

## The one-sentence version

It evolves **wiring diagrams** for tiny neural circuits, and the thing it selects for is
not "can this circuit solve the problem" but **"can this circuit *teach itself* to solve
any problem drawn from a family."**

---

## 1. What an organism is

A creature here is a **connectivity mask** `M` — an N×N grid where each cell is one
possible synapse, valued `0` (absent), `+1` (excitatory) or `−1` (inhibitory). That mask
is the entire genome.

Neurons 0–3 have fixed jobs ([index.html:509](index.html#L509)):

| index | role |
|---|---|
| 0, 1 | the two inputs — the data point (x₁, x₂) |
| 2 | **root** — the only place the true answer ever enters |
| 3 | **out** — its sign is the prediction |

Neurons 4 and up are latent/hidden, and evolution may add or delete them, so the
network's *size* is inherited too.

The real-valued weights `W` are **not** inherited. They are thrown away and reborn
random at the start of every single training run ([index.html:957](index.html#L957)).
That split is the whole point: **evolution owns the wiring, learning owns the weights.**

A detail worth knowing: `W` holds only *magnitudes* (born as `0.5·|N(0,1)|`, so
non-negative). The **sign lives in the mask** — the forward pass multiplies
`M[i][j] · W[i][j] · h[j]`. So on an inhibitory synapse, the identical "Hebbian" update
term is anti-Hebbian in effect.

## 2. How a circuit computes (one lifetime, one sample)

Not a layered feedforward net — a **travelling wave on a clock**
([index.html:837](index.html#L837)):

1. The input cells are loaded with (x₁, x₂).
2. Each tick, every neuron sums what arrived from its neighbours *last* tick and passes
   it on, clipped at a firing-rate ceiling of ±50.
3. **Every neuron may fire at most twice, ever.** Then it is spent. (The inputs are
   pre-charged — loading the data *is* their first firing.)
4. The first time the output cell fires, that value is the prediction ŷ. Positive → +1,
   anything else → −1. A cell that never speaks counts as −1.
5. **One tick later, the root cell is force-fed the error** — dℓ/dŷ of a squared-hinge
   loss. That is the only moment the true label touches the circuit.

The wave then dies out on its own. The `2N+2` tick cap is a safety rail that is
essentially never reached — measured over 12,000 random circuits, a pass actually lasts
about 2–4 ticks.

The error injection is also **not guaranteed to happen**. It is skipped when the circuit
is already right by a full margin (the derivative is exactly zero), when the output never
fired at all, or when the root already spent both its firings on ordinary forward
traffic.

## 3. How it learns — and why this is the interesting part

**There is no backpropagation.** Each synapse updates using only two numbers it can see
locally ([index.html:995-1007](index.html#L995-L1007)):

```
ΔW  =  η · (last firing of the receiving cell) × (first firing of the sending cell)  −  γ·W
```

"First firing" is the forward pass; "last firing" is *whatever came back afterwards*, if
anything did. Hence "two-signal rule." The whole proposed update is then uniformly
rescaled if its Frobenius norm exceeds `clip` (default 5).

Three consequences, because they are the crux:

- **Nothing guarantees the second signal is the error.** It is only an error signal if
  evolution has actually built a return path from the root back to that synapse — *and
  built it with the right sign around the loop*. A neuron that fires only once has
  `last == first`, so its update is pure Hebbian ("what fires together wires together")
  with no error content at all.
- **When that return path exists with the right sign, this reduces to the classical delta
  rule.** Finding that path is what the search is really doing. It is why the signed
  {−,0,+} arm beats the binary {0,1} arm: descent needs the loop to be net-negative
  somewhere. Note it depends on the *product* of signs around the loop, not on any single
  synapse.
- **The update runs on every sample regardless.** When the circuit is confidently right
  the hinge derivative is zero and no error is sent — but the Hebbian term keeps
  inflating and the −γW leak keeps rotting everything, including the teaching synapse
  itself. The margin loss exists precisely so the error *can* reach zero before the
  instructive synapse decays away ([index.html:784-793](index.html#L784-L793)).

There is also an **alignment** number reported everywhere: the cosine between what this
local rule does and what true gradient descent would do. It is computed with real
backprop through the recorded firing trace — but purely as a **ruler**. It is never fed
back into the circuit ([index.html:900-935](index.html#L900-L935)).

## 4. What the tasks are

Binary classification of 2D points. As shipped, the **wedge**: label +1 inside a
60°-half-width cone at a random angle.

The critical design choice: **every generation draws fresh tasks, and every circuit is
retrained from scratch on each one.** So a wiring can never be selected for having
already learned an answer — only for being *able to learn* a new one. That is the
meta-learning claim made into the objective
([index.html:1163-1170](index.html#L1163-L1170)).

All the families are rules on **direction alone**, and that is forced rather than chosen:
every transfer function here is positively homogeneous below the rate ceiling, so the
circuit cannot see how far out a point is, only which way it lies.

Four families form a difficulty ladder, and the page is candid that the top of it is a
wall:

| task | best straight line can get | search actually reaches |
|---|---|---|
| wedge | 83.4% | ~80% |
| noisy wedge (15% of labels flipped) | 73.2% | ~62% |
| teacher (a 6×6×6×6 ReLU net) | 80.5% | ~77% |
| **quadrants (XOR)** | **50.1% = chance** | **50.4% — it fails** |

Quadrants fails not because the architecture cannot express it (four rectified cells
wired by hand do it exactly) but because **selection has nothing to grip**: on an
antipodally symmetric rule every half-plane scores exactly chance, so the whole starting
population is uniformly worthless and one generation of selection is a coin flip.

## 5. The evolutionary loop — the actual objective

Per generation ([index.html:1456-1500](index.html#L1456-L1500)):

1. Draw 3 fresh tasks. **Every member faces the same three** — a paired comparison.
2. Each member trains from scratch on each task (50 samples), then is scored on 48 fresh
   held-out points.
3. **Fitness = held-out error rate, averaged over the three tasks. Lower is better.**
   That is the entire objective ([index.html:1105](index.html#L1105)).
4. Sort. Lowest error is the champion.
5. The champion is copied into the next generation **unchanged** (elitism), one
   generation older.
6. The remaining 19 children are drawn from the **top 3** and mutated.

So: truncation selection on the top 3, with elitism, maximizing
accuracy-at-learning-new-tasks. Nothing rewards small circuits, sparsity, or elegance
directly — size is bounded only by the fact that a useless neuron earns nothing.

The champion is then re-measured on a *fourth*, held-out task it was not selected on, and
that is the accuracy the plots report.

## 6. What a mutation is

0–4 edits per genome (geometric, ratio 0.7 → about 1.8 edits on average), each one of
([index.html:1379-1442](index.html#L1379-L1442)):

- add a synapse
- delete one
- flip its sign
- **move one endpoint** (rewire — keeps the count, changes the wiring)

and, when size is free to evolve:

- add a latent neuron (wired in with one incoming and one outgoing synapse, since an
  isolated neuron changes nothing and selection would be blind to it)
- delete a latent one

## 7. The actual contribution: giving mutation a memory

This is what the page is *about*, beyond the paper it accompanies.

Every cell of the mask carries an **age** — how many generations its value (present,
absent, or signed) has gone unchanged in that lineage. When an operator needs a target it
does not pick uniformly; each candidate gets weight **(1 + age)^(−α)**
([index.html:1305-1320](index.html#L1305-L1320)).

At α = 1, a synapse that has survived 10 generations is 11× less likely to be touched
than one born this generation. At α = 2, 121×. Beyond about α = 3 it saturates and only
slows the search down.

Two details make it a clean experiment:

- **Absent cells are aged and protected too** — a connection the search has repeatedly
  declined to make is a decision, not an absence of one.
- **α = 0 is not "protection turned down," it is the unprotected search exactly** — equal
  weights make a weighted pick land on the same cell an unweighted pick would, off the
  same random stream. Verified cell for cell.

Neurons carry their own age on the same rule, so an entrenched neuron is proportionally
harder to delete.

## 8. The punchline

Three experiments, and the story goes somewhere unexpected.

**§02 — Does age track importance?** Cut each synapse of the champion, retrain from
scratch, measure the accuracy lost. At four fixed neurons: **Spearman ρ = 0.65**, the
oldest quarter costing 27.3% accuracy when removed against 0.7% for the youngest. Age is
not a rough proxy for importance — it is nearly the same variable.

**§03 — So does protecting it help? No.** Over 200 seeds: α = 0 gets 92.5%, α = 2 gets
91.4%. Nothing, if anything slightly worse.

**Why not — and this is the good part.** Because **selection is already doing it.** A
child that breaks a load-bearing synapse loses the next round anyway. Steering mutation
away from it merely duplicates the filter that immediately follows.

**That explanation predicts something, and the prediction holds.** Weaken selection — 8
members judged on 1 task instead of 20 on 3 — and the same α is suddenly worth **+10.9
points at 5.1σ**. It is not an addition to selection pressure; it is a **substitute** for
it, visible only where the substitution is needed.

Then the page turns on itself: with the neuron count free to grow, the effect vanishes
(−0.4 points). A four-neuron circuit has at most twelve synapses and nearly all are
load-bearing; a grown one carries passengers whose removal costs nothing at any age, so
age stops identifying what matters. **The shipped settings deliberately show you the null
result, not the headline.**

## 9. Two things that are easy to misread

**The shipped defaults are not the code's defaults.** The core module sets
`NONLIN="linear"` and `TASK_KIND="half"`, but `applyNL()` and `applyTask()` at
[index.html:3505-3506](index.html#L3505-L3506) run at boot and read the markup's selected
buttons instead — so the page loads with **ReLU + wedge**. The numbers quoted on the
companion pages were measured under the *other* setting.

**On a 4-neuron circuit the transfer-function selector does nothing.** φ is applied only
to neurons with index ≥ 4, because the output's sign *is* the prediction, the root's sign
*is* the error signal, and the inputs are the data. It only starts to matter once the
search grows a hidden population.

## 10. What the controls do

| control | effect |
|---|---|
| binary {0,1} vs signed {−,0,+} | whether synapses may be inhibitory at all |
| task | wedge / noisy / teacher / quadrants — switching restarts the run |
| **α protect** | the conservation exponent; 0 reproduces the unprotected search exactly |
| Dale's law | each neuron is excitatory or inhibitory and its whole fan-out follows; flipping one inverts everything it sends |
| group by module | Louvain clustering of the champion, as a reading aid — the page is explicit that these circuits are *not* more modular than a degree-matched random graph |
| neurons / init density / seed | reseed the population (everything else is live) |
| transfer | φ for hidden cells only |
| evolve the neuron count, limit N | whether size is heritable, and a hard ceiling on it |
| population, tasks/member | **the strength of selection** — this is the knob §03 turns down |
| inner steps, edits/genome | lifetime length; mutation rate |
| η, γ, clip ‖ΔW‖ | the plasticity rule's learning rate, decay, and update-norm clip |

Everything except neurons, initial density and seed applies to the next generation
without restarting, and each change leaves an orange tick on the plots.

## 11. The learning-rule sweep (added 2026-08-23)

Everything above described a simulator with exactly one plasticity rule. The page now
carries a **learning rule** chooser and a **development** toggle row, backed by
`synaptic_learning_rules_implementation_spec.md` — a sweep asking which local rules and
developmental mechanisms actually improve within-lifetime learning. The architecture
notes live in [README.md](README.md); the running results at
[/mahmoud/evo-sim/results/](https://54.160.228.98/mahmoud/evo-sim/results/).

Three facts to keep straight when reading either page:

**The default is untouched.** `legacy` dispatches to the *verbatim* original `train()` —
same arithmetic, same RNG consumption, certified bit-exact by a 1,080-lifetime replay
suite against the pristine `upstream-v3` tag. Every published number on these pages still
reproduces.

**The legacy rule's "quirk" is a mechanism.** The original code never floors weights at
zero, so learning can drive a magnitude negative — an untracked sign flip against the
mask. On random masks that is harmless (projecting it away costs ~1.7pp, n.s.). Under
co-evolution it is *most of the performance*: the exact-legacy rule reaches 73.7%
champion accuracy, +13.3pp over the identical formula with a W≥0 floor, statistically
tied with the true-gradient oracle. Within-lifetime sign flips effectively let a fixed
mask learn its signs, and evolution builds circuits that exploit exactly that.

**Learning rules and evolution are one system.** The transfer matrix (retrain every
champion under every rule) shows legacy-evolved topologies are specialized teaching
circuits (+5.5pp self-advantage), oracle-evolved ones are pure function approximators
that collapse under legacy (47.5%, below frozen-evolved masks), and error-gated HSP
evolves the most rule-general wiring. Meanwhile the developmental modules — competition,
budgets, pruning, takeover, critical periods — are flat on fixed masks and mildly
*negative* under co-evolution at spec defaults: the outer loop already does the
structural search, which is §8's α-protection lesson wearing a new coat.

## 12. Dale's law (added 2026-08-27)

Chapter 11's headline is a sign-constraint result: the legacy rule's freedom to drive a
magnitude through zero — an untracked sign flip against the mask — is worth +13.3pp under
co-evolution. Dale's law is the biological constraint that forbids exactly that, so the
obvious next question is what it costs. Spec §59 asks it.

**Dale's law has two halves here, and they come apart.** A neuron is excitatory or
inhibitory and its whole fan-out carries that type. Because the sender is the *column* of
`M`, that means **structural Dale**: every column sign-uniform. The second half is
**plastic Dale**: no synapse's effective coefficient `M·W` may change sign within a
lifetime — which is precisely what the `W≥0` floor already enforces for every pipeline
rule and what the verbatim legacy rule violates. Crossing the two gives a clean 2×2, and
only one of its cells is actually Dale's law.

**Structural Dale is nearly free; the flip is the whole lever.**

| | genome signs free | genome Dale |
|---|---|---|
| `W` signed (flips allowed) | 73.7% | 72.1% |
| `W ≥ 0` (no flips) | 60.3% | 62.1% |

Column-uniformity costs 1.6pp when flips are allowed and is very slightly *positive*
without them. The pre-registered prediction was that the flip would become *more* valuable
under Dale, since it would be the only remaining route to sign flexibility; the
interaction came out at −3.35pp, so that is not what happens. Restricting a whole neuron's
fan-out to one sign turns out to be a mild constraint. Being unable to change a synapse's
sign during a lifetime is the expensive one.

**Weight space is what a Dale-legal rule can still choose.** In magnitude space the
credit `η·l_i·x_j` is Hebbian on `|A|`, and therefore *anti-Hebbian in effect* on an
inhibitory synapse. Under free signs evolution picked that regime per synapse; under Dale
it must pick per neuron, for an entire fan-out at once. Applying the same rule to the
effective coefficient instead (multiply credit by `M`, which Oja and BCM already offer as
an option) is the Dale-legal release valve — the spec had warned this defines a different
signed-weight rule, which is exactly why it is a separate arm. It is the best local rule
under Dale: +7.9pp over frozen against +2.4pp for its magnitude-space twin.

Two honest caveats. First, measured against the *pipeline baseline* that gap is +5.5pp
with the confidence interval clear of zero, but that baseline runs at the learning rate
the Mode I screen chose, and Mode I is a floor-effect regime whose choices need not be
good ones under evolution — chapter 11's own lesson. Against the same formula at the
canonical `η = 0.05` the gap is +2.45pp and not significant at 16 runs. `frozen` is the
anchor no tuning decision can move, so the results page prints that column beside it.

Second, "helps under Dale" only means something if it helps *more* under Dale than
without it, so a separate run crossed weight space with the genome constraint at
identical `η` for two rule families:

| effect of effective space | C6 first-last | C10 error-gated |
|---|---|---|
| genome signs free | +0.92pp | +0.65pp |
| genome Dale | +2.45pp | +2.40pp |
| interaction | +1.53pp | +1.76pp |

Both families agree in sign, and effective space is worth roughly three times as much
under Dale as without it — but no cell's interval clears zero at 16 runs. The direction is
consistent and the magnitude is not established. Sixteen evolutionary runs can show which
way a thing points; they cannot size it.

**The mechanism is the teaching synapse.** Whether a rule lets evolution build the
instructive edge `OUT←ROOT` at all tracks accuracy almost monotonically. Under Dale with
`W≥0`, the magnitude-space baseline evolves it in 13% of runs; the two effective-space
rules evolve it in 69% and 75%, and of those, 91% and 100% make it inhibitory — which
under Dale commits the ROOT *neuron* to being inhibitory, and with it everything else the
root sends. Under free signs the legacy rule builds the teacher in 94% of runs but leaves
only 27% of them inhibitory, because `W` can cross zero and the genome's sign hardly
matters. That is the whole story in one column: a magnitude-space rule under Dale mostly
cannot build a teacher, and an effective-space rule can.

**Softening the floor makes things worse.** Under Dale the `W≥0` projection is not
optional, so how the barrier is implemented becomes a real question, and the obvious guess
is that a hard absorb at zero kills synapses that might have recovered. Raising the
barrier to a small positive value instead costs **3.1 to 5.6pp** across all three rules
tried, most of it with the interval clear of zero. The champions it produces are *sparser*,
not denser, and — the number that keeps recurring — far less likely to contain the
instructive edge at all: 69% of champions build `OUT←ROOT` under a hard floor against
13–31% under a soft one. Why a soft floor should cost evolution the teacher is not
explained by anything measured here. It is a clean negative result and an open question.

**One null worth reporting, because it is really a design lesson.** A cortical E/I ratio
of 4:1 was run as its own condition. It does not survive: champions initialised at 80%
excitatory end at 44–54% excitatory *in every arm*, including `frozen`, which does no
learning at all. The reason is the mutation operator — under Dale a sign flip flips a
whole neuron chosen uniformly, so it is symmetric, its stationary distribution is 50/50,
and 200 generations is more than enough to relax there. So an `excitatory_fraction` arm
tests a **founder effect, not a sustained ratio**, and this design simply cannot ask
whether a 4:1 ratio helps. Asking it would need a ratio-preserving operator — a type
*swap* between one excitatory and one inhibitory neuron instead of a free flip. That is
recorded in the spec as a limitation rather than dressed up as a ratio result.

**What it took to be allowed to claim any of this.** Dale's law had been implemented in
the simulator since the beginning and certified by 360 of the replay suite's 1,080 stored
lifetimes — but the sweep never used it. `sweep/modes.mjs` hard-coded `dale: false` and
passed a null type vector, so a manifest asking for `dales_law: true` was validated and
then silently ignored. Turning it on came with an enforcement gate that runs before any
accuracy number is read: every genome column sign-uniform at every generation, no pipeline
arm ever leaving a negative magnitude, free-sign arms *actually* containing mixed columns
so the contrast is not vacuous, and the legacy arm still visibly violating so the
comparison keeps its teeth. The two free-sign arms inside the Dale run also carry arm
objects byte-identical to the published manifest's, so their config hashes match and their
champions must come back bit-for-bit — which they did.
