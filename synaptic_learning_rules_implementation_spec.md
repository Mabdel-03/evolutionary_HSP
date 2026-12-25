# Synaptic Learning Rule Sweep: Implementation Specification

**Target system:** Ziyin-inspired evolutionary neural-circuit simulator  
**Audience:** coding agents implementing, testing, and running the sweep  
**Status:** implementation-ready specification  
**Primary output:** a modular library of fast synaptic plasticity rules plus optional developmental competition, pruning, growth, and critical-period modules

---

## 0. Purpose

This document defines the exact computational rules, state variables, update order, configuration schema, diagnostics, and tests needed to implement a sweep of alternative synaptic learning mechanisms in the existing simulation.

The sweep separates three conceptually different processes:

1. **Fast synaptic credit assignment:** how the magnitude of an existing synapse changes after one training example.
2. **Developmental competition and homeostasis:** how synapses sharing a neuron compete for target-side and axon-side resources.
3. **Structural development:** how connections are created, pruned, stabilized, or allowed to take over vacated capacity within one simulated lifetime.

The implementation must keep these layers modular. A fast credit rule must be runnable by itself, and developmental modules must be independently toggleable on top of any fast rule.

### 0.1 Provenance and epistemic status

The rules below have three different statuses. Do not collapse them into one category in code comments, documentation, or scientific reporting.

- **Exact source-derived baseline:** `C6_CURRENT_FIRST_LAST_HSP` reproduces the current simulator and the synapse-evolution experiment in Liu Ziyin, Isaac Chuang, and Tomaso Poggio, *Heterosynaptic Circuits Are Universal Gradient Machines*.
- **Canonical literature adaptations:** Hebbian, Oja, BCM, pair-based timing-dependent plasticity, and multiplicative synaptic scaling are standard families adapted here to this simulator's unusual signed-mask, nonnegative-magnitude representation.
- **Proposed engineering formalizations:** late-only HSP, late-minus-early HSP, the specific eligibility-trace implementation, relative-efficacy competition, axon budgets, pruning scores, takeover, exuberant growth, and the critical-period schedule are hypotheses to test. They are inspired by the cited biology but are not equations claimed by Lichtman or his collaborators.

The Lichtman review motivates the developmental sequence

\[
\text{exuberance} \rightarrow \text{competition} \rightarrow \text{segregation}
\rightarrow \text{pruning} \rightarrow \text{stabilization},
\]

and emphasizes relative efficacy, branch-specific competition, full-axon resource burden, functional weakening before structural withdrawal, and winner takeover. The equations in this specification are computational realizations of those principles, not literal biological models.

---

## 1. Existing simulator contract

The implementation should preserve the current simulator's semantics unless a sweep condition explicitly overrides them.

### 1.1 Matrix convention

For every potential directed edge \(j\rightarrow i\):

- `M[i][j]` is the inherited structural/sign mask.
- `M[i][j] = 0` means the edge is absent.
- `M[i][j] = +1` means an excitatory edge.
- `M[i][j] = -1` means an inhibitory edge.
- `W[i][j] >= 0` is the learned magnitude.
- The effective signed synaptic coefficient is

\[
A_{ij}=M_{ij}W_{ij}.
\]

The forward pass uses

\[
h_i(t+1)=\phi_i\left(\sum_j M_{ij}W_{ij}h_j(t)\right),
\]

subject to the simulator's firing-count and rate limits.

**Important:** the sign belongs to `M`, not `W`. Fast learning rules must not silently turn a positive magnitude negative and thereby create an untracked sign flip.

### 1.2 Fixed neuron roles

Unless the simulator is deliberately generalized:

| Index | Role |
|---:|---|
| `0` | input 1 |
| `1` | input 2 |
| `2` | root/error-input neuron |
| `3` | output neuron |
| `>=4` | latent neurons |

### 1.3 Firing dynamics

The current system is a recurrent traveling wave on discrete ticks.

- Inputs are loaded at the beginning of the sample and count as their first firing.
- Each neuron may fire at most twice.
- The output's first nonzero firing is the prediction.
- One tick after the first output firing, the root is force-fed the task-error derivative when possible.
- Error injection may not occur if the output never fires, the loss derivative is zero, or the root has already exhausted both firings.
- A sample usually terminates after only a few ticks.

### 1.4 Current fast update

The current rule is

\[
\Delta W_{ij}=\eta\,h^{\mathrm{last}}_i h^{\mathrm{first}}_j-\gamma W_{ij}.
\]

When neuron \(i\) fires only once, `last == first`, so the rule contains a Hebbian update with no late teaching signal. When a second signal reaches \(i\), the same rule can become heterosynaptic.

### 1.5 Evolution and lifetime reset

The present simulation evolves topology/sign structure while learning magnitudes from scratch on every task. Preserve that separation:

- `M_genome` is inherited.
- `W` is reinitialized for every task/lifetime.
- Fast-rule state is reset for every task/lifetime.
- If structural development is enabled, create a mutable `M_life` copied or sampled from `M_genome`; never modify `M_genome` in place.
- Developmental changes are not inherited unless a separate, explicitly named Lamarckian experiment is added.

---

## 2. Shared notation and trace representation

For a synapse \(j\rightarrow i\), define:

| Symbol | Code field | Meaning |
|---|---|---|
| \(x_j\) | `trace.firstValue[j]` | sender's first firing value |
| \(y_i\) | `trace.firstValue[i]` | receiver's first firing value |
| \(z_i\) | `trace.secondValue[i]` | receiver's second firing value; zero if absent |
| \(l_i\) | `trace.lastValue[i]` | receiver's second value if present, otherwise first value |
| \(t^1_j\) | `trace.firstTick[j]` | sender's first firing tick |
| \(t^1_i\) | `trace.firstTick[i]` | receiver's first firing tick |
| \(t^2_i\) | `trace.secondTick[i]` | receiver's second firing tick |
| \(n_i\) | `trace.spikeCount[i]` | number of firings, currently 0, 1, or 2 |
| \(e_{ij}\) | `state.eligibility[i][j]` | persistent eligibility trace |
| \(\bar a_i\) | `state.activityEma[i]` | running activity estimate |
| \(u_{ij}\) | `state.efficacyEma[i][j]` | running edge-efficacy estimate |
| \(Q_j\) | computed | total outgoing magnitude burden of sender \(j\) |

Use zero values for missing firings, but retain explicit Boolean/tick fields. A zero-valued firing and no firing must remain distinguishable.

### 2.1 Required `SampleTrace`

```ts
interface SampleTrace {
  firstValue: Float64Array;      // length N
  secondValue: Float64Array;     // length N; 0 if no second event
  lastValue: Float64Array;       // length N
  firstTick: Int32Array;         // -1 if no first event
  secondTick: Int32Array;        // -1 if no second event
  spikeCount: Uint8Array;        // 0, 1, or 2 in the current simulator

  outputFired: boolean;
  outputValue: number;
  outputTick: number;            // -1 if absent

  rootInjectionAttempted: boolean;
  rootInjected: boolean;
  rootInjectionValue: number;
  rootInjectionTick: number;     // -1 if absent

  // Optional but strongly recommended for diagnostics and future rules.
  activationByTick?: number[][];
  parentContributionsByTick?: number[][][];
}
```

### 2.2 Required per-lifetime rule state

Allocate only fields required by the selected rule/modules, but expose one normalized interface.

```ts
interface PlasticityState {
  // Per-neuron state
  activityEma?: Float64Array;
  bcmTheta?: Float64Array;

  // Per-edge state
  eligibility?: number[][];
  efficacyEma?: number[][];
  heteroSupportEma?: number[][];
  correlationEma?: number[][];
  stabilityScore?: number[][];
  lowScoreStreak?: number[][];
  edgeBirthStep?: number[][];

  // Optional diagnostics
  lastDeltaComponents?: Record<string, number[][]>;
  structuralEvents?: StructuralEvent[];
}
```

### 2.3 Active-edge and decay masks

For all fast rules:

```js
active[i][j] = (M_life[i][j] !== 0);
```

Absent edges must have:

```js
W[i][j] = 0;
allPerEdgeState[i][j] = 0;
```

Unless a rule explicitly says otherwise, decay applies only to active edges.

---

## 3. Common update pipeline

The order of operations must be identical across rules so that comparisons do not accidentally compare different optimizers.

### 3.1 Per-sample pipeline

```text
1. Run circuit and record SampleTrace.
2. Update observational state:
   a. activity EMAs
   b. BCM thresholds
   c. eligibility traces
   d. efficacy/correlation EMAs
3. Compute fast credit-assignment delta.
4. Compute optional additive developmental deltas:
   a. relative target competition
   b. homeostatic scaling
   c. soft axon-resource penalty
5. Sum all additive components into one raw ΔW.
6. Zero all entries for absent edges.
7. Apply one global Frobenius-norm clip to the combined ΔW.
8. Apply the magnitude update and project:
       W <- clamp(W + ΔW, 0, W_max)
9. Apply hard axon-budget projection, if enabled.
10. At the configured structural cadence:
    a. update pruning/growth decisions
    b. perform pruning
    c. perform takeover
    d. perform growth
    e. enforce hard top-K target caps
11. Log metrics and structural events.
```

### 3.2 Combined norm clipping

Use the existing convention:

\[
\Delta W \leftarrow
\Delta W\min\left(1,\frac{c}{\|\Delta W\|_F+\epsilon}\right),
\]

where `c = updateClip`.

Clip the **combined** additive update, not each component separately. Still log every pre-clipping component and the final clip factor.

### 3.3 Magnitude projection

The default post-update projection is

\[
W_{ij}\leftarrow \max(0, W_{ij}+\Delta W_{ij}).
\]

Optionally cap magnitudes with `weightMax`, but do not introduce a cap in the baseline unless the current simulator already has one.

```js
W[i][j] = active[i][j]
  ? Math.min(cfg.weightMax ?? Infinity, Math.max(0, W[i][j] + delta[i][j]))
  : 0;
```

### 3.4 Component logging

Every rule should return a structured result:

```ts
interface DeltaResult {
  total: number[][];
  components: {
    credit?: number[][];
    decay?: number[][];
    homeostasis?: number[][];
    targetCompetition?: number[][];
    axonResource?: number[][];
  };
  scalars: {
    rawNorm: number;
    clippedNorm: number;
    clipFactor: number;
    activeUpdateFraction: number;
  };
}
```

---

# Part I. Fast synaptic credit-assignment rules

## 4. Rule registry

Use stable IDs in saved run manifests.

| ID | Registry key | Name | Main purpose |
|---|---|---|---|
| C0 | `frozen` | Frozen weights | architecture-only control |
| C1 | `oracle_gradient` | True-gradient oracle | attainable local-learning upper bound |
| C2 | `hebbian` | Pure Hebbian | coactivity baseline |
| C3 | `oja` | Oja-normalized Hebbian | Hebbian learning with intrinsic normalization |
| C4 | `bcm` | BCM/metaplastic | history-dependent LTP/LTD threshold |
| C5 | `stdp_pair` | Pair-based timing rule | tests event-order information |
| C6 | `hsp_first_last` | Current first-last HSP | exact legacy baseline |
| C7 | `hsp_late_only` | Late-signal-only HSP | removes one-firing Hebbian updates |
| C8 | `hsp_late_minus_early` | Late-minus-early HSP | isolates change induced by the late wave |
| C9 | `eligibility_three_factor` | Three-factor eligibility | bridges delayed local teaching signals |
| C10 | `hsp_error_gated` | Error-gated HSP | tests whether indiscriminate updates are harmful |

---

## 5. C0: Frozen weights

### 5.1 Definition

\[
\Delta W_{ij}=0.
\]

Do not apply decay. The point is to measure what the randomly initialized magnitudes and evolved topology can accomplish without within-lifetime learning.

### 5.2 Configuration

```yaml
rule:
  id: frozen
```

### 5.3 Acceptance criteria

- `W_after` must be bitwise identical to `W_before` for every sample.
- Structural modules must be disabled in the pure C0 control. A separate `frozen_weights_with_development` condition may be added, but it needs a distinct run name.

---

## 6. C1: True-gradient oracle

### 6.1 Purpose

This is a nonbiological upper-bound control. It answers whether poor performance is caused by the task/topology or by the local learning rule.

### 6.2 Definition

Use the gradient already computed for the simulator's alignment diagnostic.

If the diagnostic directly returns \(g^W_{ij}=\partial \ell/\partial W_{ij}\), update

\[
\Delta W_{ij}=-\eta g^W_{ij}-\gamma W_{ij}.
\]

If it instead returns the gradient with respect to the effective signed matrix \(A=M\odot W\), convert it by the chain rule:

\[
g^W_{ij}=M_{ij}g^A_{ij},
\]

then apply the same update.

### 6.3 Edge cases

- If the output never fires and the existing diagnostic defines no gradient, follow the diagnostic's current behavior exactly and log `oracleGradientDefined=false`.
- Do not fabricate a surrogate gradient only for C1 unless all rule comparisons are rerun with the same output/no-output convention.
- Zero absent-edge gradients.

### 6.4 Configuration

```yaml
rule:
  id: oracle_gradient
  eta: 0.01
  gamma: 0.0
```

### 6.5 Acceptance criteria

- A sufficiently small update should not increase the same differentiable loss on a deterministic trace, except where projection or nondifferentiability intervenes.
- The cosine alignment of C1 with the negative oracle gradient should be approximately `1.0` before clipping and projection.

---

## 7. C2: Pure Hebbian

### 7.1 Primary magnitude-space rule

For active edge \(j\rightarrow i\):

\[
\Delta W_{ij}=\eta y_i x_j-\gamma W_{ij}.
\]

This uses the sender's first event and receiver's first event only. No late signal enters.

### 7.2 Sign semantics

The update changes the nonnegative magnitude. Because the effective weight is \(A_{ij}=M_{ij}W_{ij}\), strengthening an inhibitory edge makes its effective coefficient more negative. Do not multiply the Hebbian term by `M` in this primary condition; doing so would define a different signed-weight rule.

### 7.3 Missing events

If either neuron has no first firing, the plastic term is zero and only decay remains.

### 7.4 Pseudocode

```js
forEachActiveEdge((i, j) => {
  const pre = trace.firstValue[j];
  const post = trace.firstValue[i];
  delta[i][j] = cfg.eta * post * pre - cfg.gamma * W[i][j];
});
```

### 7.5 Configuration

```yaml
rule:
  id: hebbian
  eta: 0.01
  gamma: 0.001
```

### 7.6 Diagnostics

Log:

- fraction of active edges with nonzero coactivity term;
- fraction potentiated versus depressed before projection;
- magnitude lost to the `W >= 0` projection;
- weight norm and maximum weight over lifetime.

---

## 8. C3: Oja-normalized Hebbian

Oja's original rule assumes that the learned synaptic value is itself signed. This simulator stores sign and magnitude separately, so the implementation must make the chosen weight space explicit.

### 8.1 Recommended effective-weight form

Let \(A_{ij}=M_{ij}W_{ij}\). Apply the canonical Oja update to \(A\):

\[
\Delta A_{ij}=\eta y_i\left(x_j-y_iA_{ij}\right)-\gamma A_{ij}.
\]

Convert to magnitude space:

\[
\Delta W_{ij}=M_{ij}\Delta A_{ij}
=\eta M_{ij}y_ix_j-\eta y_i^2W_{ij}-\gamma W_{ij}.
\]

This is `weight_space: effective` and should be the primary Oja condition.

### 8.2 Literal magnitude-space ablation

To reproduce the formula exactly as written when \(W\) is treated as the learned value:

\[
\Delta W_{ij}=\eta y_i(x_j-y_iW_{ij})-\gamma W_{ij}.
\]

Use `weight_space: magnitude`. Treat this as a separate ablation because it is not equivalent when inhibitory edges exist.

### 8.3 Pseudocode

```js
forEachActiveEdge((i, j) => {
  const x = trace.firstValue[j];
  const y = trace.firstValue[i];
  if (cfg.weightSpace === "effective") {
    delta[i][j] =
      cfg.eta * M[i][j] * y * x
      - cfg.eta * y * y * W[i][j]
      - cfg.gamma * W[i][j];
  } else {
    delta[i][j] =
      cfg.eta * y * (x - y * W[i][j])
      - cfg.gamma * W[i][j];
  }
});
```

### 8.4 Configuration

```yaml
rule:
  id: oja
  eta: 0.01
  gamma: 0.0
  weight_space: effective   # effective | magnitude
```

### 8.5 Diagnostics

- incoming magnitude norm per receiver;
- effective signed norm per receiver;
- maximum weight;
- projection loss;
- PCA-style variance capture is optional and probably not directly meaningful on the current task family.

---

## 9. C4: BCM/metaplastic rule

The BCM family makes the sign of plasticity depend on a slowly varying postsynaptic threshold.

### 9.1 Postsynaptic activity transformation

Classical BCM is usually formulated for nonnegative firing rates. The current simulator may produce signed values. Support both modes:

```text
activity_mode = abs   -> r_i = |y_i|       [recommended primary]
activity_mode = raw   -> r_i = y_i         [literal signed ablation]
activity_mode = relu  -> r_i = max(0, y_i) [optional]
```

### 9.2 Sliding threshold

At sample \(s\), use the threshold from the previous sample to compute plasticity, then update it:

\[
\theta_i^{(s+1)}=(1-\rho_\theta)\theta_i^{(s)}
+\rho_\theta\left(r_i^{(s)}\right)^2.
\]

Initialize `theta_i` to either `thetaInit` or the first observed \(r_i^2\). Use `thetaInit` for deterministic comparisons.

### 9.3 Recommended effective-weight update

\[
\Delta A_{ij}=\eta x_jy_i(r_i-\theta_i)-\gamma A_{ij},
\]

so

\[
\Delta W_{ij}=\eta M_{ij}x_jy_i(r_i-\theta_i)-\gamma W_{ij}.
\]

### 9.4 Literal magnitude-space ablation

\[
\Delta W_{ij}=\eta x_jy_i(r_i-\theta_i)-\gamma W_{ij}.
\]

### 9.5 Pseudocode

```js
const oldTheta = state.bcmTheta.slice();

forEachActiveEdge((i, j) => {
  const x = trace.firstValue[j];
  const y = trace.firstValue[i];
  const r = activityTransform(y, cfg.activityMode);
  const signAdapter = cfg.weightSpace === "effective" ? M[i][j] : 1;
  delta[i][j] =
    cfg.eta * signAdapter * x * y * (r - oldTheta[i])
    - cfg.gamma * W[i][j];
});

for (let i = 0; i < N; i++) {
  const r = activityTransform(trace.firstValue[i], cfg.activityMode);
  state.bcmTheta[i] =
    (1 - cfg.thetaRate) * oldTheta[i] + cfg.thetaRate * r * r;
}
```

### 9.6 Configuration

```yaml
rule:
  id: bcm
  eta: 0.01
  gamma: 0.001
  theta_rate: 0.01
  theta_init: 1.0
  activity_mode: abs
  weight_space: effective
```

### 9.7 Diagnostics

- threshold trajectory per neuron;
- fraction of updates above versus below the threshold;
- correlation between threshold and lifetime activity;
- runaway-weight and silent-neuron rates.

---

## 10. C5: Pair-based timing-dependent plasticity

This rule tests whether the order of the traveling wave itself contains useful learning information.

### 10.1 Event pair

The primary version uses first sender and first receiver events:

\[
\Delta t_{ij}=t_i^1-t_j^1.
\]

If either event is missing, the plastic term is zero.

### 10.2 Timing kernel

\[
K(\Delta t)=
\begin{cases}
A_+\exp(-\Delta t/\tau_+), & \Delta t>0,\\
-A_-\exp(\Delta t/\tau_-), & \Delta t<0,\\
k_0, & \Delta t=0.
\end{cases}
\]

Default `k0 = 0`.

### 10.3 Analog amplitude modes

Because this simulator's events carry signed real values rather than identical positive spikes, implement:

```text
signed_product:   q_ij = x_j y_i       [primary computational condition]
absolute_product: q_ij = |x_j y_i|     [event-only biological-style ablation]
unit_event:       q_ij = 1             [pure timing ablation]
```

Then

\[
\Delta W_{ij}=\eta q_{ij}K(\Delta t_{ij})-\gamma W_{ij}.
\]

### 10.4 Optional all-pairs extension

If the firing cap is later increased, an optional all-pairs rule may sum over every pre/post event pair. Do not mix this into the primary two-firing sweep.

### 10.5 Pseudocode

```js
forEachActiveEdge((i, j) => {
  if (trace.firstTick[i] < 0 || trace.firstTick[j] < 0) {
    delta[i][j] = -cfg.gamma * W[i][j];
    return;
  }

  const dt = trace.firstTick[i] - trace.firstTick[j];
  const K = timingKernel(dt, cfg);
  const q = amplitude(trace.firstValue[j], trace.firstValue[i], cfg.amplitudeMode);
  delta[i][j] = cfg.eta * q * K - cfg.gamma * W[i][j];
});
```

### 10.6 Configuration

```yaml
rule:
  id: stdp_pair
  eta: 0.01
  gamma: 0.001
  a_plus: 1.0
  a_minus: 1.0
  tau_plus: 1.0
  tau_minus: 1.0
  zero_lag_value: 0.0
  amplitude_mode: signed_product
```

### 10.7 Interpretation constraint

A negative result under the two-firing, two-to-four-tick regime does not establish that timing-dependent plasticity is broadly ineffective. It establishes only that this compressed event-order signal did not help in this simulator.

---

## 11. C6: Current first-last heterosynaptic rule

### 11.1 Definition

For every active edge \(j\rightarrow i\):

\[
\Delta W_{ij}=\eta l_ix_j-\gamma W_{ij},
\]

where

\[
l_i=
\begin{cases}
z_i, & n_i=2,\\
y_i, & n_i=1,\\
0, & n_i=0.
\end{cases}
\]

### 11.2 Exact legacy requirement

This implementation must reproduce the current code path exactly, including:

- which firing counts as first and last;
- whether decay occurs on every active edge;
- norm clipping;
- order of clipping, update, and any existing weight handling;
- behavior when the output or root does not fire.

Before refactoring, write a deterministic replay test comparing the old and new implementations on at least 1,000 stored traces.

### 11.3 Pseudocode

```js
forEachActiveEdge((i, j) => {
  delta[i][j] =
    cfg.eta * trace.lastValue[i] * trace.firstValue[j]
    - cfg.gamma * W[i][j];
});
```

### 11.4 Configuration

```yaml
rule:
  id: hsp_first_last
  eta: 0.05
  gamma: 0.01
```

### 11.5 Required decomposition metric

For each receiver, classify its local term as:

```text
no_post_event: n_i = 0
one_event_hebbian: n_i = 1
second_event_heterosynaptic_candidate: n_i = 2
```

This is only a lower-bound classification. A second event is not necessarily an error signal.

---

## 12. C7: Late-signal-only HSP

### 12.1 Question

Does the one-firing Hebbian component of C6 help, or does it inject task-irrelevant plasticity that evolution must suppress?

### 12.2 Definition

\[
\Delta W_{ij}=\eta\mathbf 1[n_i=2]z_ix_j-\gamma W_{ij}.
\]

A receiver that fires once produces no credit term.

### 12.3 Decay policies

Support three policies because this is a central confound:

```text
always:       decay every active edge every sample [primary]
when_late:    decay only edges whose receiver had a second event
never:        no explicit decay
```

The primary C7 comparison against C6 should use `always`, holding decay constant.

### 12.4 Pseudocode

```js
forEachActiveEdge((i, j) => {
  const hasLate = trace.spikeCount[i] >= 2;
  const credit = hasLate
    ? cfg.eta * trace.secondValue[i] * trace.firstValue[j]
    : 0;
  const decay = decayApplies(hasLate, cfg.decayPolicy)
    ? -cfg.gamma * W[i][j]
    : 0;
  delta[i][j] = credit + decay;
});
```

### 12.5 Configuration

```yaml
rule:
  id: hsp_late_only
  eta: 0.05
  gamma: 0.01
  decay_policy: always
```

### 12.6 Diagnostics

- fraction of edges eligible for a late update;
- receiver-level second-event coverage;
- root-to-synapse late-signal coverage;
- update norm lost relative to C6 because one-event terms were removed.

---

## 13. C8: Late-minus-early HSP

### 13.1 Question

Is the change in the receiver induced by the returning wave more informative than its raw late state?

### 13.2 Definition

\[
\Delta W_{ij}=\eta\mathbf 1[n_i=2](z_i-y_i)x_j-\gamma W_{ij}.
\]

If the second event exactly reproduces the first, the credit term is zero.

### 13.3 Pseudocode

```js
forEachActiveEdge((i, j) => {
  const hasLate = trace.spikeCount[i] >= 2;
  const teachingChange = hasLate
    ? trace.secondValue[i] - trace.firstValue[i]
    : 0;
  delta[i][j] =
    cfg.eta * teachingChange * trace.firstValue[j]
    - cfg.gamma * W[i][j];
});
```

### 13.4 Configuration

```yaml
rule:
  id: hsp_late_minus_early
  eta: 0.05
  gamma: 0.01
  decay_policy: always
```

### 13.5 Optional normalized variant

A later ablation may use

\[
\frac{z_i-y_i}{|y_i|+\epsilon},
\]

but this must not be silently substituted for the primary rule.

---

## 14. C9: Three-factor eligibility-trace rule

### 14.1 Motivation

The forward event creates a local eligibility trace. A delayed local modulator later converts that trace into a weight update.

### 14.2 Eligibility bases

Support two primary bases:

```text
pre_only: ξ_ij = x_j
pre_post: ξ_ij = x_j y_i
```

Update once per sample after the forward/first-event information is known:

\[
e_{ij}^{(s)}=\lambda_e e_{ij}^{(s-1)}+\xi_{ij}^{(s)}.
\]

### 14.3 Local modulator

Support:

```text
second:          m_i = z_i                  if n_i = 2, else 0
late_minus_early:m_i = z_i - y_i            if n_i = 2, else 0
after_root:      same as second, but only if secondTick >= rootInjectionTick
```

The primary sweep should include both `pre_only + second` and `pre_post + second` if compute permits. If only one is chosen, use `pre_post + second`.

### 14.4 Weight update

\[
\Delta W_{ij}=\eta m_i e_{ij}-\gamma W_{ij}.
\]

### 14.5 Persistence modes

```text
lifetime: eligibility persists across training samples [primary]
per_sample: eligibility resets to zero at sample start
consume: after a nonzero modulator, set e_ij <- (1-c)e_ij
```

For `consume`, use `consumeFraction` in `[0,1]`.

### 14.6 Update order

Use the current sample's newly updated eligibility:

```text
observe first events -> update e -> observe/use late modulator -> compute ΔW
```

Do not use the previous eligibility by accident.

### 14.7 Pseudocode

```js
// 1. Update eligibility.
forEachActiveEdge((i, j) => {
  const x = trace.firstValue[j];
  const y = trace.firstValue[i];
  const xi = cfg.eligibilityBasis === "pre_only" ? x : x * y;
  state.eligibility[i][j] =
    cfg.lambda * state.eligibility[i][j] + xi;
});

// 2. Compute modulated update.
forEachActiveEdge((i, j) => {
  const m = localModulator(i, trace, cfg);
  delta[i][j] =
    cfg.eta * m * state.eligibility[i][j]
    - cfg.gamma * W[i][j];
});

// 3. Optional trace consumption.
if (cfg.consumeFraction > 0) {
  forEachActiveEdge((i, j) => {
    if (localModulator(i, trace, cfg) !== 0) {
      state.eligibility[i][j] *= (1 - cfg.consumeFraction);
    }
  });
}
```

### 14.8 Configuration

```yaml
rule:
  id: eligibility_three_factor
  eta: 0.01
  gamma: 0.001
  lambda: 0.9
  eligibility_basis: pre_post
  modulator: second
  persistence: lifetime
  consume_fraction: 0.0
```

### 14.9 Diagnostics

- eligibility norm and sparsity;
- distribution of trace age at modulation;
- fraction of eligibility mass never modulated;
- update alignment as a function of teaching delay;
- whether large persistent traces cause clipping.

---

## 15. C10: Error-gated HSP

### 15.1 Question

Does applying Hebbian growth and decay on samples with no teaching event damage useful pathways?

### 15.2 Gate definitions

Implement three gates as distinct configurations:

1. **Global root gate**

\[
g_i=\mathbf 1[\texttt{trace.rootInjected}].
\]

This is a useful ablation but is not strictly local to every synapse.

2. **Local after-root gate**

\[
g_i=\mathbf 1[n_i=2]\mathbf 1[t_i^2\ge t_{\mathrm{root}}].
\]

This uses only the receiver's late-event timing plus a globally observable root-event time in the simulator.

3. **Any-late gate**

\[
g_i=\mathbf 1[n_i=2].
\]

This reduces to a gated form of C7.

### 15.3 Signal choices

```text
last:             s_i = l_i
second:           s_i = z_i
late_minus_early: s_i = z_i - y_i
```

### 15.4 Update

\[
\Delta W_{ij}=\eta g_i s_i x_j + D_{ij},
\]

where decay is chosen independently:

```text
always:     D_ij = -γW_ij
when_gated: D_ij = -γg_iW_ij
never:      D_ij = 0
```

The most informative first comparison is:

```yaml
rule:
  id: hsp_error_gated
  gate: local_after_root
  signal: second
  decay_policy: when_gated
```

against the same condition with `decay_policy: always`.

### 15.5 Pseudocode

```js
forEachActiveEdge((i, j) => {
  const g = gateForReceiver(i, trace, cfg);
  const s = teachingSignal(i, trace, cfg);
  const credit = cfg.eta * g * s * trace.firstValue[j];
  const decay = decayTerm(g, W[i][j], cfg);
  delta[i][j] = credit + decay;
});
```

### 15.6 Interpretation

If the global-gated rule wins but the local gate does not, the gain may come from privileged experimenter information rather than a plausible local mechanism. Report those conditions separately.

---

# Part II. Developmental and homeostatic modules

## 16. Module registry

| ID | Registry key | Mechanism |
|---|---|---|
| D1 | `homeostatic_scaling` | multiplicative target-activity scaling |
| D2 | `relative_target_competition` | inputs compete within a postsynaptic target |
| D3 | `axon_resource_budget` | branches of one sender share an outgoing budget |
| D4 | `pruning_with_patience` | persistently weak branches are deleted |
| D5 | `synaptic_takeover` | survivors inherit vacated target capacity |
| D6 | `exuberant_growth` | early overconnectivity and optional activity-biased growth |
| D7 | `critical_period` | time-varying structural and synaptic plasticity |
| D8 | `target_winner_cap` | hard or soft cap on surviving inputs per target |

Modules D1-D3 produce additive or projective weight changes. D4-D8 alter structure or schedules.

---

## 17. D1: Postsynaptic homeostatic scaling

### 17.1 Activity sample

Choose one definition and log it in the manifest:

```text
abs_first:      a_i = |y_i|                      [primary]
rms_events:     a_i = sqrt((y_i^2 + z_i^2)/n_i) 
spike_count:    a_i = n_i
```

For `rms_events`, define zero when `n_i = 0`.

### 17.2 Running activity

\[
\bar a_i\leftarrow(1-\rho_a)\bar a_i+\rho_a a_i.
\]

### 17.3 Multiplicative scaling update

For every active incoming edge to receiver \(i\):

\[
\Delta W^{\mathrm{scale}}_{ij}
=\eta_s(a_i^\star-\bar a_i)W_{ij}.
\]

This scales all active inputs to the same target proportionally, preserving their ratios before other modules act.

### 17.4 Pseudocode

```js
for (let i = 0; i < N; i++) {
  const a = activitySample(i, trace, cfg);
  state.activityEma[i] =
    (1 - cfg.emaRate) * state.activityEma[i] + cfg.emaRate * a;
}

forEachActiveEdge((i, j) => {
  deltaScale[i][j] =
    cfg.eta * (cfg.targetActivity - state.activityEma[i]) * W[i][j];
});
```

### 17.5 Configuration

```yaml
development:
  homeostatic_scaling:
    enabled: true
    eta: 0.001
    ema_rate: 0.01
    target_activity: 1.0
    activity_sample: abs_first
```

### 17.6 Tests

- If `activityEma == targetActivity`, the scaling term is zero.
- Underactivity increases every nonzero incoming magnitude proportionally.
- Overactivity decreases every incoming magnitude proportionally.

---

## 18. D2: Relative-efficacy competition at each target

### 18.1 Motivation

Inputs should be evaluated relative to the other inputs converging on the same target, not only by absolute strength.

### 18.2 Per-sample edge-efficacy signal

For active edge \(j\rightarrow i\), compute:

\[
c_{ij}=|A_{ij}x_j|,
\]

and an optional late-support signal

\[
h_{ij}=\mathbf 1[n_i=2]|z_ix_j|.
\]

Combine:

\[
q_{ij}=a_c c_{ij}+a_h h_{ij}.
\]

Update the EMA:

\[
u_{ij}\leftarrow(1-\rho_u)u_{ij}+\rho_u q_{ij}.
\]

### 18.3 Relative share within a receiver

Let \(\mathrm{In}(i)=\{k:M_{ik}\ne0\}\), \(d_i=|\mathrm{In}(i)|\):

\[
r_{ij}=\frac{u_{ij}+\epsilon}
{\sum_{k\in\mathrm{In}(i)}(u_{ik}+\epsilon)}.
\]

If `d_i <= 1`, set the competition delta to zero.

### 18.4 Primary uniform-share competition

\[
\Delta W^{\mathrm{comp}}_{ij}
=\beta W_{ij}\left(r_{ij}-\frac{1}{d_i}\right).
\]

Above-average inputs grow; below-average inputs shrink.

### 18.5 Optional mass-centered variant

The primary formula does not exactly conserve total incoming magnitude when magnitudes differ. An optional variant uses

\[
\bar r_i^W=
\frac{\sum_k W_{ik}r_{ik}}
{\sum_kW_{ik}+\epsilon},
\]

\[
\Delta W^{\mathrm{comp}}_{ij}
=\beta W_{ij}(r_{ij}-\bar r_i^W).
\]

Name it `centering: weight_mass`. Keep it separate from `centering: uniform_share`.

### 18.6 Configuration

```yaml
development:
  relative_target_competition:
    enabled: true
    beta: 0.005
    ema_rate: 0.05
    contribution_weight: 1.0
    late_support_weight: 1.0
    centering: uniform_share
    epsilon: 1.0e-8
```

### 18.7 Diagnostics

- entropy of \(r_{i\cdot}\) for every target;
- efficacy rank versus eventual survival;
- target-level winner margin, `largest r - second largest r`;
- competition delta norm;
- correlation of `r_ij` with edge age, magnitude, and ablation importance.

---

## 19. D3: Axon-wide resource competition

### 19.1 Outgoing burden

For sender \(j\):

\[
Q_j=\sum_{i:M_{ij}\ne0}W_{ij}.
\]

This couples otherwise independent outgoing branches.

### 19.2 Soft penalty

\[
\Delta W^{\mathrm{axon}}_{ij}
=-\kappa W_{ij}
\max\left(0,\frac{Q_j}{B_j}-1\right).
\]

Use this as an additive pre-clipping term.

### 19.3 Hard projection

After the clipped additive update and nonnegative projection:

\[
W_{\cdot j}\leftarrow
W_{\cdot j}\min\left(1,\frac{B_j}{Q_j+\epsilon}\right).
\]

### 19.4 Budget initialization

Support:

```text
absolute: B_j = configured scalar
initial_multiple: B_j = b * Q_j at lifetime initialization
fanout_scaled: B_j = b0 + b1 * sqrt(outdegree_j)
```

Primary sweep: `initial_multiple` with multipliers `0.5`, `1.0`, and `2.0`.

### 19.5 Configuration

```yaml
development:
  axon_resource_budget:
    enabled: true
    mode: soft                  # soft | hard | soft_and_hard
    kappa: 0.005
    budget_mode: initial_multiple
    budget_multiplier: 1.0
    epsilon: 1.0e-8
```

### 19.6 Tests

- Hard projection must guarantee `Q_j <= B_j + tolerance`.
- A sender below budget receives no soft penalty.
- Two branches of the same sender must be coupled through the same `Q_j`.

---

## 20. D4: Branch-specific pruning with patience

### 20.1 State components

Maintain normalized or bounded estimates for each active edge:

1. Relative efficacy \(r_{ij}\) from D2.
2. Heterosynaptic support

\[
\tilde h_{ij}=\operatorname{EMA}(|z_ix_j|\mathbf 1[n_i=2]).
\]

Normalize with

\[
h^N_{ij}=\frac{\tilde h_{ij}}{\tilde h_{ij}+s_h+\epsilon}.
\]

3. Coactivity consistency. A simple bounded signal is

\[
c^{\mathrm{sample}}_{ij}=\operatorname{sign}(x_jy_i)
\]

when both are nonzero, else zero. Maintain an EMA and map it to `[0,1]`:

\[
c^N_{ij}=\frac{\operatorname{clip}(\bar c_{ij},-1,1)+1}{2}.
\]

4. Sender burden

\[
b^N_j=\operatorname{clip}(Q_j/(B_j+\epsilon),0,b_{\max})/b_{\max}.
\]

### 20.2 Stability score

\[
s_{ij}=a_r r_{ij}+a_h h^N_{ij}+a_c c^N_{ij}-a_b b^N_j.
\]

Recommended initial coefficients:

```yaml
relative_efficacy_weight: 0.5
hetero_support_weight: 0.3
correlation_weight: 0.2
burden_weight: 0.2
```

These are engineering defaults, not fitted biological parameters.

### 20.3 Threshold modes

Support:

```text
absolute: score < theta
within_target_quantile: edge is in bottom q among incoming edges to target i
within_network_quantile: edge is in bottom q among all active edges
```

Use `within_target_quantile` as the primary Lichtman-inspired condition.

### 20.4 Patience

At each structural check:

```js
if (edgeIsBelowThreshold(i, j)) lowScoreStreak[i][j] += 1;
else lowScoreStreak[i][j] = 0;
```

Prune when

```js
lowScoreStreak[i][j] >= patienceChecks
```

### 20.5 Pruning event

When pruning \(j\rightarrow i\):

```js
const lostMagnitude = W[i][j];
M_life[i][j] = 0;
W[i][j] = 0;
resetAllEdgeState(i, j);
recordStructuralEvent({
  type: "prune",
  pre: j,
  post: i,
  lostMagnitude,
  score,
  step,
});
```

### 20.6 Optional safety guards

All guards must be explicit config fields because they change the evolutionary search landscape.

```yaml
preserve_output_reachability: false
preserve_root_reachability: false
minimum_in_degree: 0
minimum_out_degree: 0
allow_self_loops: inherit_simulator_setting
```

Primary scientific runs should generally let selection punish disconnected circuits rather than silently protecting them. Use reachability guards only as dedicated engineering ablations.

### 20.7 Configuration

```yaml
development:
  pruning_with_patience:
    enabled: true
    structural_interval: 5
    threshold_mode: within_target_quantile
    bottom_quantile: 0.25
    patience_checks: 3
    hetero_scale: 1.0
    burden_clip_max: 2.0
```

### 20.8 Required causal-sequence logs

For every pruned edge, store at least the final ten structural-check snapshots of:

- magnitude;
- relative efficacy;
- stability score;
- late support;
- sender burden;
- target winner margin.

This permits testing whether functional weakening precedes deletion.

---

## 21. D5: Synaptic takeover

### 21.1 Trigger

Takeover occurs immediately after an edge is pruned and before growth at the same structural step.

### 21.2 Redistribution amount

If pruned edge \(j\rightarrow i\) had magnitude \(w_{\mathrm{lost}}\), redistribute

\[
R=\rho_{\mathrm{take}}w_{\mathrm{lost}}.
\]

### 21.3 Recipient distribution

For surviving active incoming edges \(k\rightarrow i\):

\[
p_{ik}=
\frac{\exp(s_{ik}/T)}
{\sum_{\ell\in\mathrm{In}(i)}\exp(s_{i\ell}/T)}.
\]

Then

\[
W_{ik}\leftarrow W_{ik}+Rp_{ik}.
\]

If no survivors exist, discard the capacity and log `takeoverUnallocated=true`.

### 21.4 Sign policy

Support:

```text
all_survivors: every surviving input can receive capacity [primary]
same_mask_sign: only inputs with the same mask sign as the removed edge
```

### 21.5 Resource-budget interaction

After takeover, reapply any hard D3 budget projection. Log how much redistributed capacity was removed by the axon budget.

### 21.6 Configuration

```yaml
development:
  synaptic_takeover:
    enabled: true
    redistribution_fraction: 0.5
    temperature: 0.25
    sign_policy: all_survivors
```

### 21.7 Tests

- Before hard budget projection, total added survivor magnitude must equal `rhoTake * lostMagnitude` within tolerance.
- `rhoTake=0` must be a no-op.
- Lower temperature must concentrate allocation more strongly on the highest-score survivor.

---

## 22. D6: Exuberant connectivity and activity-biased growth

This module has two separable parts: initial overconnectivity and ongoing early-life growth.

### 22.1 Initial exuberance

At lifetime start:

\[
M_{\mathrm{life}}=M_{\mathrm{genome}}\lor M_{\mathrm{temporary}},
\]

where absent candidate edges are added independently with probability `pExtra`.

For each new temporary edge:

- assign a sign according to the configured sign policy;
- initialize magnitude with `birthWeightDistribution`;
- set edge birth step to zero;
- mark `isTemporary=true` for diagnostics only. The pruning rule must not automatically prefer or punish temporary edges unless an explicit condition does so.

### 22.2 Sign policies

```text
signed_uniform: +1 or -1 with probability 0.5
match_presynaptic_dale: use sender's inherited excitatory/inhibitory identity
inherit_sign_prior: sample using genome-level p(excitatory)
excitatory_only: +1
```

Respect the simulator's binary/signed and Dale-law settings.

### 22.3 Ongoing growth score

For each absent candidate \(j\rightarrow i\), define

\[
g_{ij}=b_c\operatorname{EMA}(|x_jy_i|)
+b_h\operatorname{EMA}(|m_ix_j|)
+b_0,
\]

where \(m_i\) is the selected late modulator and `b0` is a small exploration floor.

Because absent edges do not transmit, their coactivity score is observational rather than causal. Maintain a candidate-score matrix only when growth is enabled.

### 22.4 Growth sampling

At a structural step during the growth window:

1. Determine the number of growth proposals from `growthEventsPerCheck` or a Poisson draw.
2. Sample absent candidates with probability proportional to

\[
\exp(g_{ij}/T_g).
\]

3. Add the edge, assign its sign, initialize magnitude, and reset edge-specific state.

### 22.5 Configuration

```yaml
development:
  exuberant_growth:
    enabled: true
    initial_extra_probability: 0.3
    ongoing_growth: true
    growth_events_per_check: 1
    coactivity_weight: 1.0
    late_support_weight: 1.0
    exploration_floor: 0.01
    sampling_temperature: 0.5
    sign_policy: signed_uniform
    birth_weight_distribution:
      type: half_normal
      scale: 0.1
```

### 22.6 Structural bookkeeping

Maintain separate counts for:

- inherited edges present at lifetime start;
- temporary exuberant edges;
- edges grown after training began;
- edges pruned;
- edges surviving to adulthood.

---

## 23. D7: Critical-period schedule

### 23.1 Lifetime progress

For `innerSteps` training examples and zero-based sample index `s`:

\[
p=\frac{s}{\max(1,\mathrm{innerSteps}-1)}\in[0,1].
\]

### 23.2 Structural closure

Structural updates are permitted only when

\[
p<p_{\mathrm{close}}.
\]

At or after closure:

- no growth;
- no pruning;
- no hard top-K deletions;
- takeover is irrelevant because no pruning occurs.

### 23.3 Suggested schedules

Growth:

\[
g(p)=g_0\exp(-p/\tau_g).
\]

Competition:

\[
\beta(p)=\beta_{\max}\left(1-\exp(-p/\tau_\beta)\right).
\]

Fast plasticity:

\[
\eta(p)=\eta_0\left[\eta_{\mathrm{floor}}+(1-\eta_{\mathrm{floor}})\exp(-p/\tau_\eta)
\right].
\]

A simpler piecewise primary schedule is easier to audit:

| Lifetime fraction | Growth | Competition | Pruning | Fast plasticity |
|---|---:|---:|---:|---:|
| `0` to `growth_end` | high | low | off or weak | full |
| `growth_end` to `close` | low | high | on | full or decaying |
| `close` to `1` | off | optional weight competition only | off | floor or full |

### 23.4 Configuration

```yaml
development:
  critical_period:
    enabled: true
    schedule: piecewise
    growth_end_fraction: 0.25
    structural_close_fraction: 0.75
    early_competition_multiplier: 0.1
    mature_competition_multiplier: 1.0
    early_pruning_enabled: false
    eta_floor_fraction: 0.25
```

### 23.5 Rewiring challenge

For dedicated experiments, swap input channels or rewire a selected pathway at lifetime fractions `0.25`, `0.50`, and `0.75`, then measure recovery. This challenge is an evaluation protocol, not part of the learning rule.

---

## 24. D8: Soft or hard target-winner cap

The NMJ often matures toward one surviving input, but central recurrent circuits do not generally obey a universal one-input rule. Therefore `K=1` is a sweep value, not a default biological truth.

### 24.1 Hard top-K

At a structural check in the pruning/maturation phase, for each receiver \(i\):

1. Rank active incoming edges by `stabilityScore`, breaking ties deterministically by edge index or seeded RNG.
2. If `inDegree(i) > K`, mark all edges below the top `K` as pruning candidates.
3. Either prune immediately or send them through D4 patience. Primary condition: use D4 patience.

### 24.2 Soft competition temperature

An optional soft version computes

\[
p_{ij}=\operatorname{softmax}(s_{ij}/T_K)
\]

and uses the target distribution to modulate D2. Anneal `T_K` over development. This changes competition continuously but does not guarantee exactly `K` survivors.

### 24.3 Configuration

```yaml
development:
  target_winner_cap:
    enabled: true
    mode: hard_top_k
    k: 2                       # 1 | 2 | 4 | null
    use_pruning_patience: true
    active_after_fraction: 0.25
```

### 24.4 Tests

- After immediate hard enforcement, every target has at most `K` inputs.
- With patience enabled, excess edges are candidates but are not deleted before the required number of checks.
- `K: null` is a no-op.

---

# Part III. Composite rules

## 25. Candidate A: Lichtman-HSP composite

### 25.1 Additive update

Use late-only HSP plus relative competition, homeostatic scaling, axon burden, and decay:

\[
\boxed{
\begin{aligned}
\Delta W_{ij}={}&
\eta\mathbf 1[n_i=2]z_ix_j\\
&+\beta W_{ij}\left(r_{ij}-\frac{1}{d_i}\right)\\
&+\eta_s(a_i^\star-\bar a_i)W_{ij}\\
&-\kappa W_{ij}\max\left(0,\frac{Q_j}{B_j}-1\right)\\
&-\gamma W_{ij}.
\end{aligned}}
\]

Then apply:

1. combined norm clipping;
2. magnitude projection;
3. optional hard axon-budget projection;
4. delayed branch-specific pruning;
5. takeover;
6. critical-period closure.

### 25.2 Recommended first configuration

```yaml
rule:
  id: hsp_late_only
  eta: 0.05
  gamma: 0.01
  decay_policy: always

development:
  homeostatic_scaling:
    enabled: true
    eta: 0.001
    ema_rate: 0.01
    target_activity: 1.0
  relative_target_competition:
    enabled: true
    beta: 0.005
    ema_rate: 0.05
  axon_resource_budget:
    enabled: true
    mode: soft_and_hard
    kappa: 0.002
    budget_mode: initial_multiple
    budget_multiplier: 1.0
  pruning_with_patience:
    enabled: true
    structural_interval: 5
    threshold_mode: within_target_quantile
    bottom_quantile: 0.25
    patience_checks: 3
  synaptic_takeover:
    enabled: true
    redistribution_fraction: 0.5
    temperature: 0.25
  critical_period:
    enabled: true
    structural_close_fraction: 0.75
```

---

## 26. Candidate B: Lichtman three-factor composite

Replace the direct HSP credit term with an eligibility trace:

\[
e_{ij}\leftarrow\lambda_e e_{ij}+x_jy_i,
\]

\[
\Delta W^{\mathrm{credit}}_{ij}=\eta m_i e_{ij},
\]

where primary \(m_i=z_i\mathbf 1[n_i=2]\). Keep D1-D7 otherwise identical to Candidate A.

This candidate should be prioritized when the late signal is delayed or intermittent.

---

# Part IV. Software architecture

## 27. Recommended module layout

The existing single-file web implementation can initially import these modules, or the same separation can be emulated with sections in one file.

```text
src/
  plasticity/
    types.js
    registry.js
    shared.js
    rules/
      frozen.js
      oracleGradient.js
      hebbian.js
      oja.js
      bcm.js
      stdpPair.js
      hspFirstLast.js
      hspLateOnly.js
      hspLateMinusEarly.js
      eligibilityThreeFactor.js
      hspErrorGated.js
    development/
      homeostaticScaling.js
      relativeCompetition.js
      axonBudget.js
      pruning.js
      takeover.js
      growth.js
      criticalPeriod.js
      winnerCap.js
  sweep/
    manifests.js
    runner.js
    logging.js
    pairedRandomness.js
  tests/
    plasticityRules.test.js
    developmentModules.test.js
    deterministicReplay.test.js
```

### 27.1 Registry interface

```ts
interface PlasticityRule {
  id: string;
  initState(ctx: InitContext, cfg: RuleConfig): PlasticityState;
  observeTrace?(ctx: SampleContext, state: PlasticityState, cfg: RuleConfig): void;
  computeCreditDelta(
    ctx: SampleContext,
    state: PlasticityState,
    cfg: RuleConfig
  ): number[][];
  afterUpdate?(ctx: SampleContext, state: PlasticityState, cfg: RuleConfig): void;
}
```

```js
export const RULES = {
  frozen,
  oracle_gradient,
  hebbian,
  oja,
  bcm,
  stdp_pair,
  hsp_first_last,
  hsp_late_only,
  hsp_late_minus_early,
  eligibility_three_factor,
  hsp_error_gated,
};
```

### 27.2 Development interface

```ts
interface DevelopmentModule {
  id: string;
  initState?(ctx, state, cfg): void;
  observeTrace?(ctx, state, cfg): void;
  computeAdditiveDelta?(ctx, state, cfg): number[][];
  projectWeights?(ctx, state, cfg): void;
  structuralStep?(ctx, state, cfg): StructuralEvent[];
}
```

### 27.3 Central update function

```js
function learnFromSample(ctx, rule, modules, state, cfg) {
  rule.observeTrace?.(ctx, state, cfg.rule);
  for (const mod of modules) mod.observeTrace?.(ctx, state, cfg.development[mod.id]);

  const components = {};
  components.credit = rule.computeCreditDelta(ctx, state, cfg.rule);

  for (const mod of modules) {
    if (mod.computeAdditiveDelta) {
      components[mod.id] = mod.computeAdditiveDelta(
        ctx, state, cfg.development[mod.id]
      );
    }
  }

  const raw = sumComponents(components);
  zeroAbsentEdges(raw, ctx.MLife);
  const { delta, clipFactor } = clipFrobenius(raw, cfg.updateClip);
  applyMagnitudeUpdate(ctx.W, delta, ctx.MLife, cfg.weightMax);

  for (const mod of modules) {
    mod.projectWeights?.(ctx, state, cfg.development[mod.id]);
  }

  const events = [];
  if (isStructuralCheck(ctx)) {
    for (const mod of orderedStructuralModules(modules)) {
      events.push(...(mod.structuralStep?.(
        ctx, state, cfg.development[mod.id]
      ) ?? []));
    }
  }

  rule.afterUpdate?.(ctx, state, cfg.rule);
  return buildSampleMetrics(ctx, state, components, raw, delta, clipFactor, events);
}
```

### 27.4 Structural-module order

Use this fixed order:

```text
1. update scores and low-score streaks
2. identify pruning candidates
3. prune
4. takeover
5. grow new edges
6. enforce top-K policy
7. reapply hard resource budgets
8. validate matrix/state invariants
```

Document any intentional deviation.

---

## 28. Determinism and paired randomness

Rule comparisons must use matched stochastic inputs.

### 28.1 Random streams

Derive independent deterministic sub-seeds from one run seed:

```text
seed_task
seed_initial_mask
seed_initial_weights
seed_evolution_mutation
seed_development_growth
seed_takeover_ties
seed_rule_specific
```

A rule that does not use a stream must not advance it. Use counter-based generation or separate PRNG objects.

### 28.2 Fixed-mask comparison

For every mask and task:

- identical `W0`;
- identical training examples and order;
- identical held-out examples;
- identical firing stochasticity, if any;
- identical rule-independent structural randomness.

### 28.3 Co-evolution comparison

Each rule receives its own evolutionary population, but starting masks, initial task stream, and mutation-seed schedule should be matched where possible.

---

# Part V. Sweep design

## 29. Stage 0: sanity controls

Before the full sweep, implement and validate:

1. C0 frozen.
2. C1 true-gradient oracle.
3. C6 current first-last HSP.
4. A norm-matched random-update control, optional key `random_norm_matched`.

Also log:

- output-firing rate;
- root-injection attempt and success rates;
- fraction of neurons receiving second events;
- fraction of active edges receiving nonzero credit terms;
- update clipping rate;
- weight projection rate.

Add a dedicated engineering control in which root error injection uses a reserved modulatory event rather than consuming one of the root's two ordinary firings. Name this condition explicitly; do not change the baseline silently.

---

## 30. Stage 1: fast-rule screen

Run C0-C10 with topology fixed within each lifetime and no structural developmental modules.

### 30.1 Primary settings

- neuron count: `N = 8`;
- signed mask;
- Dale's law off;
- initial density: `0.5`;
- tasks: wedge, noisy wedge, teacher;
- do not use quadrants/XOR as the sole first-stage ranking task because the current evolutionary initialization has a nearly flat selection signal there;
- matched tasks, masks, and weight initializations;
- 12 to 20 paired seeds for screening;
- 30 to 50 paired seeds for confirmation.

### 30.2 Learning-curve checkpoints

Evaluate after approximately:

```text
1, 2, 5, 10, 25, 50 training examples
```

Record both held-out accuracy and continuous held-out loss.

### 30.3 Matched tuning budget

Do not force numerically identical learning rates across rules. Give every rule the same number of tuning trials.

Common grid around current values:

```yaml
eta_multiplier: [0.25, 1.0, 4.0]
gamma_multiplier: [0.0, 0.25, 1.0, 4.0]
```

Rule-specific grids:

```yaml
eligibility_lambda: [0.0, 0.5, 0.9]
stdp_tau_ticks: [0.5, 1.0, 2.0]
bcm_theta_rate: [0.001, 0.01, 0.1]
```

---

## 31. Stage 2: developmental factorial

Take the top two or three fast rules and cross them with four binary factors:

| Factor | Off | On |
|---|---|---|
| target competition | none | D2 |
| axon resource constraint | none | D3 |
| structural refinement | none | D4 + D5 |
| critical period | constant | D7 |

This is a `2^4 = 16` condition factorial per fast rule. A fractional factorial may screen main effects first, but the final confirmatory design should include interactions.

### 31.1 Follow-up levels

For promising combinations:

```yaml
initial_density: [0.2, 0.5, 0.8, 1.0]
competition_beta_over_credit_eta: [0.0, 0.1, 0.5, 1.0]
axon_budget_initial_multiple: [0.5, 1.0, 2.0]
pruning_bottom_quantile: [0.10, 0.25, 0.40]
pruning_patience_examples_or_checks: [5, 15, 30]
takeover_fraction: [0.0, 0.5, 1.0]
structural_close_fraction: [0.25, 0.50, 0.75, 1.0]
target_k: [1, 2, 4, null]
```

Convert patience values to structural checks consistently when `structuralInterval > 1`.

---

## 32. Minimum viable 11-arm sweep

Implement these first if compute is limited:

| Arm | Fast rule | Developmental modules |
|---:|---|---|
| 1 | C0 frozen | none |
| 2 | C1 oracle gradient | none |
| 3 | C6 current first-last HSP | none |
| 4 | C7 late-only HSP | none |
| 5 | C8 late-minus-early HSP | none |
| 6 | C9 eligibility, pre-post + second | none |
| 7 | C2 pure Hebbian | none |
| 8 | C3 Oja, effective space | none |
| 9 | C4 BCM, abs activity/effective space | none |
| 10 | C7 late-only HSP | D2 + D3 |
| 11 | C7 late-only HSP | D2 + D3 + D4 + D5 + D7 |

C5 STDP should be included as a twelfth arm when feasible. It is omitted from the minimum only to keep the first run compact, not because it is unimportant.

---

## 33. Stage 3: generative-development experiment

In the ambitious version, the genome encodes rule parameters rather than one exact adult graph.

### 33.1 Heritable parameter set

\[
\theta=\{P_{\mathrm{connect}},P_{\mathrm{sign}},\eta,\gamma,
\beta,\kappa,B,K,\theta_{\mathrm{prune}},p_{\mathrm{close}},g_{\mathrm{growth}}\}.
\]

For each evaluation task:

1. sample or expand an initial candidate graph from \(\theta\);
2. initialize magnitudes and plasticity state;
3. run learning plus development;
4. evaluate the resulting adult graph;
5. discard the adult graph and repeat with a new developmental seed.

### 33.2 Fitness reporting

Initially report performance and costs separately. Later, an explicit objective may be

\[
F(\theta)=
\mathbb E[\text{task performance}]
-\lambda_{\mathrm{wire}}\mathbb E[C_{\mathrm{wire}}]
-\lambda_{\mathrm{dev}}\mathbb E[C_{\mathrm{dev}}].
\]

Do not introduce wiring/development costs before measuring the unconstrained Pareto frontier.

### 33.3 Key generative-connectome result

Measure whether independent developmental realizations under one genotype have:

- low exact edge overlap;
- high similarity of performance;
- high similarity of sparsity, degree distributions, motifs, and path statistics.

---

# Part VI. Evaluation and logging

## 34. Primary performance metrics

| Metric | Definition |
|---|---|
| held-out accuracy | fresh examples after the configured training budget |
| held-out continuous loss | same task loss before thresholding |
| area under learning curve | integral/sum across evaluation checkpoints |
| examples to threshold | first sample count reaching target accuracy/loss |
| worst-decile task performance | robustness across task draws |
| success probability | fraction of runs reaching a predeclared criterion |

Rank methods with a Pareto frontier over performance, wiring cost, activity cost, and robustness rather than hiding everything in one unvalidated scalar.

---

## 35. Credit-assignment diagnostics

Record:

- cosine alignment with the true negative gradient;
- sign agreement with the true negative gradient;
- raw and clipped update norms;
- clipping frequency;
- projection-to-zero frequency;
- one-event Hebbian update fraction;
- second-event update fraction;
- root-injection success rate;
- fraction of receivers reached after root injection;
- path length from root to modulated neurons;
- teaching-signal delay distribution;
- eligibility mass created, consumed, and never used;
- consistency-score diagnostics already present in the HSP implementation, if available.

Alignment is diagnostic only and must not enter fitness in the primary sweep.

---

## 36. Developmental diagnostics

### 36.1 Relative efficacy predicts survival

For every edge alive at a structural checkpoint, predict eventual survival from current `r_ij`, stability score, and magnitude. Report AUROC, average precision, and calibrated survival curves.

### 36.2 Functional weakening precedes deletion

Align edge trajectories to pruning time and plot mean/median:

- magnitude;
- relative efficacy;
- late support;
- stability score;

for several checks before deletion.

### 36.3 Takeover follows deletion

Measure the change in surviving incoming magnitudes immediately after a competitor disappears, separated by `takeoverFraction` condition.

### 36.4 Branch-specificity

For each sender, determine whether some outgoing branches survive while others are pruned. Report within-neuron variance in branch fate and pruning time.

### 36.5 Asynchrony

Report the distribution of pruning times within senders and targets.

### 36.6 Structure versus function reproducibility

Across developmental seeds, compare:

- exact edge Jaccard similarity;
- signed-edge Jaccard similarity;
- degree-distribution distance;
- motif-vector similarity;
- modularity difference;
- root-to-output path statistics;
- final performance difference.

### 36.7 Functional continuity during turnover

Evaluate held-out behavior immediately before and after every structural event. Report transient performance drops and recovery time.

---

## 37. Cost and robustness metrics

Record:

- final edge count and density;
- total magnitude \(\sum W_{ij}\);
- effective signed norm \(\|M\odot W\|_F\);
- firing events per prediction;
- number of growth, pruning, and takeover events;
- total magnitude created and deleted;
- accuracy after random deletion of `5%`, `10%`, and `20%` of adult edges;
- accuracy after targeted deletion of highest-efficacy edges;
- recovery after early versus late rewiring;
- variance across weight, task, evolutionary, and developmental seeds.

---

## 38. Per-sample JSON logging schema

```json
{
  "run_id": "...",
  "seed": 123,
  "generation": 17,
  "member_id": 4,
  "task_id": "...",
  "sample_index": 12,
  "rule_id": "hsp_late_only",
  "config_hash": "...",

  "output_fired": true,
  "output_value": 0.83,
  "root_injected": true,
  "root_injection_tick": 3,
  "second_event_neuron_fraction": 0.375,

  "loss_before": 0.42,
  "loss_after_optional_probe": 0.39,
  "accuracy_probe": 0.71,

  "raw_update_norm": 1.82,
  "clipped_update_norm": 1.82,
  "clip_factor": 1.0,
  "projection_loss_norm": 0.04,
  "gradient_alignment": 0.31,
  "gradient_sign_agreement": 0.58,

  "edge_count": 27,
  "total_weight_magnitude": 13.2,
  "firing_event_count": 11,
  "structural_events": []
}
```

Store per-edge histories in a separate compressed table rather than bloating every sample row.

---

# Part VII. Testing requirements

## 39. Deterministic unit-test trace

Use a one-edge test with active edge `j -> i`:

```text
M[i][j] = +1
W[i][j] = 0.5
x_j = 2
first receiver y_i = 3
second receiver z_i = -1
last receiver l_i = -1
eta = 0.1
gamma = 0.01
```

Expected pre-clipping deltas:

| Rule | Credit term | Decay | Total |
|---|---:|---:|---:|
| C2 Hebbian | `0.1*3*2 = 0.6` | `-0.005` | `0.595` |
| C6 first-last | `0.1*(-1)*2 = -0.2` | `-0.005` | `-0.205` |
| C7 late-only | `-0.2` | `-0.005` | `-0.205` |
| C8 late-minus-early | `0.1*(-1-3)*2 = -0.8` | `-0.005` | `-0.805` |

For a trace with no second receiver event:

- C6 uses `last = first` and totals `0.595`.
- C7 has zero credit and totals `-0.005` under `decay_policy=always`.
- C8 has zero credit and totals `-0.005`.

### 39.1 Oja test

For the same positive edge, effective-space Oja without explicit decay:

\[
0.1\cdot3\cdot(2-3\cdot0.5)=0.15.
\]

With `gamma=0.01`, expected total is `0.145`.

### 39.2 Timing test

Use `t_pre=1`, `t_post=2`, `A_plus=1`, `tau_plus=1`, so

\[
K=e^{-1}.
\]

Verify the exact amplitude mode and expected sign.

---

## 40. Invariant tests

Every rule/module must pass:

1. **Absent-edge invariant:** absent edges remain `M=0`, `W=0`, and have zero state.
2. **Magnitude invariant:** `W >= 0` after every update.
3. **Sign invariant:** fast learning never changes `M`.
4. **Shape invariant:** all matrices remain `N x N` after neuron growth/deletion operations.
5. **Legacy equivalence:** refactored C6 matches the old implementation on stored traces.
6. **Deterministic replay:** same manifest and seeds produce identical logs.
7. **No hidden task leakage:** only the root injection can access the label in local-rule conditions.
8. **Combined clipping:** logged total equals the sum of components before one common clip.
9. **State reset:** weights and rule state reset between tasks; no leakage across task evaluations.
10. **Genome immutability:** within-lifetime structural development never mutates `M_genome`.

---

## 41. Rule-specific tests

### C7

- One receiver event implies zero credit term.
- Two events imply the second value, not `last` reconstructed incorrectly.

### C8

- If `z == y`, credit is exactly zero.
- Missing second event does not use `-y` accidentally.

### C9

- Eligibility decays geometrically under zero new activity.
- Current sample's eligibility is used when a modulator arrives.
- `per_sample` mode resets exactly.
- `consume_fraction=1` clears traces after modulation.

### C10

- Global gate is zero when root injection fails.
- Local gate is zero for a second event before root injection.
- Decay policy is independent of signal choice.

### D1

- Equal target and EMA activity gives zero scaling.
- Ratio of two incoming weights is preserved by D1 alone before clipping/caps.

### D2

- Equal efficacy shares yield zero `uniform_share` competition.
- Single-input targets have zero competition.

### D3

- Hard projection enforces every sender budget.

### D4

- An edge is not pruned before `patienceChecks` consecutive failures.
- One above-threshold check resets the streak.

### D5

- Redistribution is conserved before resource projection.

### D6

- Growth never overwrites an active edge.
- Sign policy respects Dale's law when enabled.

### D7

- No structural event occurs at or after closure.

### D8

- Immediate mode enforces the cap exactly.

---

## 42. Integration and regression tests

Run at least:

1. A 4-neuron exact replay of the source HSP experiment.
2. An 8-neuron fixed-mask paired-rule comparison.
3. One full evolutionary generation with every rule.
4. A structural-development lifetime with growth, pruning, takeover, and closure.
5. A serialization/resume test that produces the same continuation as an uninterrupted run.
6. A browser performance test to ensure instrumentation does not make the interactive simulation unusable.

---

# Part VIII. Configuration manifest

## 43. Full example

```yaml
experiment:
  name: stage2_late_hsp_development
  seed: 20260823
  paired_randomness: true
  repetitions: 50

simulation:
  neurons: 8
  signed_mask: true
  dales_law: false
  initial_density: 0.5
  firing_limit: 2
  rate_clip: 50
  update_clip: 5
  weight_init:
    type: half_normal
    scale: 0.5
  inner_steps: 50
  heldout_examples: 48
  tasks_per_member: 3
  task_family: wedge

rule:
  id: hsp_late_only
  eta: 0.05
  gamma: 0.01
  decay_policy: always

weight_constraints:
  min: 0
  max: null

development:
  homeostatic_scaling:
    enabled: true
    eta: 0.001
    ema_rate: 0.01
    target_activity: 1.0
    activity_sample: abs_first

  relative_target_competition:
    enabled: true
    beta: 0.005
    ema_rate: 0.05
    contribution_weight: 1.0
    late_support_weight: 1.0
    centering: uniform_share

  axon_resource_budget:
    enabled: true
    mode: soft_and_hard
    kappa: 0.002
    budget_mode: initial_multiple
    budget_multiplier: 1.0

  pruning_with_patience:
    enabled: true
    structural_interval: 5
    threshold_mode: within_target_quantile
    bottom_quantile: 0.25
    patience_checks: 3

  synaptic_takeover:
    enabled: true
    redistribution_fraction: 0.5
    temperature: 0.25
    sign_policy: all_survivors

  exuberant_growth:
    enabled: false

  critical_period:
    enabled: true
    schedule: piecewise
    growth_end_fraction: 0.25
    structural_close_fraction: 0.75
    early_competition_multiplier: 0.1
    mature_competition_multiplier: 1.0
    early_pruning_enabled: false

  target_winner_cap:
    enabled: false

logging:
  per_sample: true
  per_edge_interval: 5
  save_traces_for_fraction: 0.01
  compute_oracle_alignment: true
  compute_ablation_importance_at_end: true
```

A strict schema validator is recommended so malformed manifests fail loudly.

---

## 44. Manifest validation rules

Reject configurations when:

- `rule.id` is unknown;
- `W` may become signed while sign is still stored in `M`;
- pruning/takeover is enabled without mutable `M_life`;
- takeover is enabled while pruning is disabled;
- `target_winner_cap.k < 1`;
- critical-period fractions are outside `[0,1]`;
- `growth_end_fraction > structural_close_fraction` for the piecewise schedule;
- a hard budget is nonpositive;
- `theta_rate`, EMA rates, or eligibility `lambda` are outside `[0,1]`;
- a rule requiring oracle gradients is run without the diagnostic gradient implementation;
- paired comparisons use different task or weight seeds.

---

# Part IX. Analysis modes

## 45. Mode I: Same-mask learner comparison

Use a fixed bank of masks. Train every learning rule from identical initial magnitudes on identical task streams.

**Estimand:** learning-rule quality conditional on topology.

---

## 46. Mode II: Rule-specific co-evolution

Run a separate evolutionary search for each rule under matched initial populations and task schedules.

**Estimand:** how effectively evolution can discover circuits that exploit each rule.

---

## 47. Mode III: Cross-rule transfer matrix

For each champion evolved under rule \(A\):

1. keep its topology/sign mask;
2. reset magnitudes;
3. train it with rule \(B\);
4. evaluate all \(A\times B\) pairs.

This matrix reveals whether a rule evolves generally useful topologies or highly specialized teaching circuits.

---

# Part X. Known confounds and required controls

## 48. Two-firing limit

The two-firing cap strongly favors rules designed around a first and second signal. A poor C5 timing result under this regime is not a general rejection of temporal plasticity. Run a later control with four or eight allowed events and longer traces.

## 49. Root-event exhaustion

If the root consumes both firings during ordinary traffic, no error is injected. Report this failure mode by rule and topology. Add, but clearly label, a reserved-modulatory-event control.

## 50. Pruning can destroy the teacher pathway early

Delay pruning or use long patience during the initial growth phase. Compare:

- immediate pruning;
- delayed pruning;
- no pruning;
- pruning only after teaching coverage exceeds a threshold.

Do not add the coverage guard to the primary rule without naming it, because it uses a high-level diagnostic.

## 51. Hyperparameter fairness

Use equal tuning budgets, not equal numerical values. Report the searched grid, selected configuration, seed count, and clipping rate for every rule.

## 52. XOR/quadrants landscape

Do not rank first-stage rules solely on quadrants. The current initial population can present a flat fitness signal even when the architecture is expressive enough. Use it later with a continuous margin objective, curriculum, novelty/diversity pressure, or seeded nonlinear motifs.

## 53. Structural development versus evolutionary mutation

Within-lifetime pruning is not equivalent to increasing the outer-loop deletion mutation rate. Keep these mechanisms separate in code and logs.

---

# Part XI. Definition of done

## 54. Implementation checklist

- [ ] `SampleTrace` records first/second values and ticks without ambiguity.
- [ ] Rule registry contains C0-C10 under stable IDs.
- [ ] C6 passes exact legacy replay.
- [ ] All rules return additive magnitude-space deltas and preserve mask signs.
- [ ] One combined norm clip is applied after summing modules.
- [ ] `W >= 0` is enforced after every update.
- [ ] D1-D8 are independently toggleable.
- [ ] Structural development modifies `M_life`, never `M_genome`.
- [ ] Pruning, takeover, growth, and top-K events are logged with causes and magnitudes.
- [ ] Separate deterministic PRNG streams support paired comparisons.
- [ ] Unit and invariant tests pass.
- [ ] Stage 0 controls reproduce expected behavior.
- [ ] Stage 1 can run all rules from one manifest family.
- [ ] Fixed-mask, co-evolution, and cross-rule-transfer modes are implemented.
- [ ] Metrics include learning performance, alignment, teaching coverage, clipping, structure, cost, and robustness.
- [ ] Every saved run contains a complete config, source-code commit hash, schema version, and deterministic seed manifest.

---

# Part XII. Source notes

## 55. Simulator and HSP basis

- Liu Ziyin, Isaac Chuang, and Tomaso Poggio. **Heterosynaptic Circuits Are Universal Gradient Machines.** arXiv:2505.02248, 2025. https://arxiv.org/abs/2505.02248
- Local project description: **Ziyin-Sim_HowItWorks.md**, especially the signed-mask/nonnegative-magnitude representation, two-firing traveling wave, root error injection, first-last update, fresh-task meta-learning objective, and evolutionary loop.

## 56. Canonical plasticity references

- Erkki Oja. **A simplified neuron model as a principal component analyzer.** *Journal of Mathematical Biology* 15, 267-273, 1982. https://doi.org/10.1007/BF00275687
- Elie L. Bienenstock, Leon N. Cooper, and Paul W. Munro. **Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex.** *Journal of Neuroscience* 2(1), 32-48, 1982. https://doi.org/10.1523/JNEUROSCI.02-01-00032.1982
- Guo-qiang Bi and Mu-ming Poo. **Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type.** *Journal of Neuroscience* 18(24), 10464-10472, 1998. https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998
- Gina G. Turrigiano et al. **Activity-dependent scaling of quantal amplitude in neocortical neurons.** *Nature* 391, 892-896, 1998. https://doi.org/10.1038/36103

## 57. Lichtman-inspired developmental basis

The attached technical review synthesizes the primary literature and clearly separates direct findings from theoretical formalization. Particularly relevant primary studies include:

- Mario Buffelli et al. **Genetic evidence that relative synaptic efficacy biases the outcome of synaptic competition.** *Nature* 424, 430-434, 2003. https://doi.org/10.1038/nature01844
- Narayanan Kasthuri and Jeff W. Lichtman. **The role of neuronal identity in synaptic competition.** *Nature* 424, 426-430, 2003. https://doi.org/10.1038/nature01836
- Mark K. Walsh and Jeff W. Lichtman. **In vivo time-lapse imaging of synaptic takeover associated with naturally occurring synapse elimination.** *Neuron* 37, 67-73, 2003. https://doi.org/10.1016/S0896-6273(02)01142-X
- Daniel L. Bishop et al. **Axon branch removal at developing synapses by axosome shedding.** *Neuron* 44, 651-661, 2004. https://doi.org/10.1016/j.neuron.2004.10.026
- Jeff C. Tapia et al. **Pervasive synaptic branch removal in the mammalian neuromuscular system at birth.** *Neuron* 74, 816-829, 2012. https://doi.org/10.1016/j.neuron.2012.04.017
- Yoav Meirovitch et al. **Connectomic evidence that ordered activity drives neuromuscular network formation.** *Nature Neuroscience* 29, 1873-1884, 2026. https://doi.org/10.1038/s41593-026-02344-7

## 58. Final interpretation rule

When reporting results, use language such as:

> “This computational module operationalizes a developmental principle motivated by Lichtman's work.”

Do not write:

> “Lichtman's learning rule is Equation X.”

No single equation in this specification is established as a universal biological synaptic rule, and the NMJ endpoint of single innervation should not be generalized wholesale to recurrent central circuits.

---

# Part XIII. Dale's law sweep

## 59. Dale's law rule sweep

Added 2026-08-27. This part is written before its data exists; §59.7's predictions and
§59.8's gates are pre-registered in the sense §29 uses, and the gate functions are
committed to `analysis/gate.mjs` before the first run.

### 59.0 Provenance and epistemic status

Per §0.1: `C6e` and `C10e` are **source variants**, the exact C6/C10 credit expressions
re-expressed in effective-weight space. `C12` is a **canonical literature adaptation**
(Vogels et al. 2011 inhibitory synaptic plasticity, adapted to this simulator's signed
mask and two-firing trace). `C11` is a **proposed engineering formalization**: no
literature claims these exact type-conditioned rates. Per §58, do not describe any of them
as "the" biological rule for excitatory or inhibitory synapses.

### 59.1 What Dale's law is here

A neuron is excitatory or inhibitory and every synapse it sends carries that type. Under
§1.1's convention the sender is the COLUMN index, so the law has two separable halves:

- **Structural Dale.** Every column of `M` is sign-uniform: `M[i][j] != 0` implies
  `M[i][j] = S[j]` for a per-neuron type vector `S`.
- **Plastic Dale.** No live synapse's effective coefficient `A_ij = M_ij * W_ij` may change
  sign within a lifetime.

§3.3's `W >= 0` projection already guarantees plastic Dale for every registry rule. The
verbatim legacy `train` of §11 does not: it clamps symmetrically at `+/-WCLIP`, so a
magnitude may cross zero. On a Dale genome that is a measurable violation, not a
formality; the stored fixture case used by the §59.9 teeth test inverts a large fraction of
its live synapses within five samples.

### 59.2 Genome construction

`signsFor` / `daleProject` / `daleSignsFrom` already exist in the simulator core and are
certified by the §42.1 replay gate (360 of its 1080 stored lifetimes and one of its four
generation cases run under Dale). The sweep consumes them and must not modify them.

Two initialisations, both offered:

- `random` (default): draw independent per-neuron types, then project. A tunable
  `excitatory_fraction` generalises `signsFor`'s fixed 0.5; at 0.5 the generalisation
  reproduces `signsFor` draw for draw, which §59.9 pins.
- `project_majority`: take the closest Dale-legal genome to this exact free-sign mask by
  majority vote over each sender's out-edges. Consumes no randomness. Note it is biased
  excitatory, because `daleSignsFrom` resolves a tie (including the empty 0-0 tie) to +1.

`daleProject` rewrites only the signs of already-live cells, so `nnz(M)` is unchanged.
A Dale arm and a free-sign arm at the same stream address therefore share their mask
support bit-exactly and differ only in the sign pattern, and §28's legacy pairing adapter
stays aligned without special handling. Dale must be settable **per arm**, not only per
simulation block, because §46's pairing is computed within a single run: the four cells of
§59.6's factorial have to share one manifest to be paired.

The type vector `S` must be logged with every champion. It is **not** recoverable from `M`:
in the published Mode II champions 25.5% of neurons have no out-edges at all, and
`daleSignsFrom` would report every one of them as excitatory.

### 59.3 Rules

`eM[k]` is `M[i][j]` for edge `k`. Under a Dale genome that value IS the presynaptic
neuron's type, which is what gives these rules their intended reading; run them without
Dale as the control that separates "conditioning on a synapse's sign" from "Dale's law".

**C6e `hsp_first_last_effective`, C10e `hsp_error_gated_effective`.** The C6p and C10
credit expressions applied to the effective coefficient rather than the magnitude:

\[
\Delta A_{ij} = \eta\, s_i x_j - \gamma A_{ij}
\quad\Longrightarrow\quad
\Delta W_{ij} = \eta\, M_{ij} s_i x_j - \gamma W_{ij}.
\]

Because \(M^2 = 1\) the decay term is identical in both weight spaces. Multiplying decay by
`eM` as well is the implementation trap and is pinned by a test. §8.3 warns that folding
`M` into the Hebbian term defines a different signed-weight rule; that warning is correct,
which is why these are separate registry ids and why magnitude space stays the default
everywhere it is the default today.

The motivation is specific to Dale. In magnitude space the credit is Hebbian on `|A|` and
therefore anti-Hebbian in effect on an inhibitory column. Under free signs evolution chose
that regime per synapse; under Dale it must choose per neuron, for a whole fan-out at once.
Effective space is the rule that moves each `A` as far in the C6 direction as Dale permits
and then stops at the boundary.

**C11 `hsp_dale_typed`.** Type-conditioned rates: `eta * etaInhMult` and
`gamma * gammaInhMult` on inhibitory columns, `eta` and `gamma` on excitatory ones. At unit
multipliers in magnitude space it is bit-identical to C6p, which is its own control.
`etaInhMult = 0` freezes inhibitory plasticity entirely and asks whether it matters at all.

**C12 `inhibitory_homeostatic`.** Excitatory columns run the C6p credit; inhibitory columns
run

\[
\Delta W_{ij} = \eta_I\,\bar x_j\,(r_i - \rho_0) - \gamma W_{ij},
\qquad \bar x_j = \min(|x_j|, c),\quad r_i = \min(\phi(y_i), c),
\]

with fixed point \(r_i = \rho_0\). Raising `W` on an inhibitory synapse makes the receiver
less active, so a receiver above target strengthens its inhibition and the sign above is
the stabilising one. Two design decisions:

- The inhibitory branch is **ungated**. Homeostatic plasticity is not instructive and must
  keep running on the samples where §2.1's root injection never fires.
- The rate cap `c` is required, not cosmetic. Latent neurons are post-`phi` and sit near
  `|first| ~ 0.3`, but the four role neurons of §1.2 are linear and signed and the root
  saturates at `RCEIL = 50`. Without a cap one ceiling-pinned root swamps the homeostatic
  term at every neuron it targets. Default `c = 5`, above every class's p90 and below that
  tail.

### 59.4 Floor modes

Under Dale the `W >= 0` projection is mandatory, so how it is implemented becomes a
question rather than an implementation detail. Two modes:

- `clamp` with `wFloor = 0`: the current behaviour, character for character. **This must
  remain the default**, so §42's replay gate and every published number are untouched.
- `soft_floor` with `wFloor > 0`: the absorbing barrier is raised off zero so a synapse
  cannot die outright. Exactly equal to `clamp` in the limit `wFloor -> 0`, which is what
  makes the comparison controlled.

A reflecting boundary was considered and **rejected**: it is non-monotone in the update, so
a larger negative update would yield a larger positive weight, strengthening exactly the
synapse the rule is trying to remove, and it breaks the descent property that makes C1
interpretable as a ceiling.

Expect this axis to be a small effect. The barrier is sticky rather than absorbing: every
HSP-family credit reads only the trace and never `W`, so a zeroed synapse revives as soon
as `l_i x_j` turns favourable. It is also a provable no-op on latent-to-latent edges, where
both endpoints are post-ReLU and the credit cannot be negative.

The magnitude discarded by the projection (§35 asks for it and it has never been logged)
must now be recorded, split by presynaptic type.

### 59.5 Development under Dale

D6's `drawSign` picks a grown edge's sign per EDGE, so `signed_uniform` breaks column
uniformity mid-lifetime with nothing to catch it. A `match_presynaptic_dale` policy is
added; under Dale it is the only legal choice and the manifest validator must reject the
others rather than warn. D4 pruning, D8's cap, and D1 to D3 are Dale-safe: they only delete
or feed additive deltas through the same projection. D5 takeover only adds nonnegative
magnitude to a receiver's surviving inputs and is Dale-safe unconditionally; note that its
`same_mask_sign` option acquires a stronger reading under Dale, namely "redistribute an
excitatory branch's capacity only among the receiver's other excitatory inputs".

### 59.6 The sign-freedom decomposition

Cross genome constraint with lifetime constraint. Two cells are already published in the
Mode II table; the other two require no rule or pipeline change at all, only Dale on the
same two arms at the same fixed `eta = 0.05`, `gamma = 0.01`.

| | genome signs free | genome Dale |
|---|---|---|
| `W` signed | `hsp_first_last` (published 73.7%) | new |
| `W >= 0` | `hsp_first_last_legacy_projected` (published 60.3%) | new, the only cell that is Dale's law |

Label the cells `(G0,W±)`, `(G0,W+)`, `(GD,W±)`, `(GD,W+)` and reserve the phrase "Dale's
law" for `(GD,W+)`: the top-right cell has a Dale genome but a rule that inverts effective
signs within the lifetime, so its circuit is not Dale-compliant.

### 59.7 Pre-registered predictions

**Framing correction, stated here because the sweep is built on it.** It is tempting to
read the published +13.34pp as the cost of the `W >= 0` floor. It is not. C1, the
true-gradient oracle, is a registry rule and is subject to the identical floor, and it
reaches 73.3%, statistically tied with the unfloored legacy arm. A floored,
magnitude-space learner therefore already attains the top of the published table. The
13.34pp is what sign-flip freedom is worth **to the C6 credit expression specifically**, and
the gap between C6p at 60.3% and C1 at 73.3% is a credit-assignment gap, not a
feasible-set limit. This sweep asks whether a Dale-legal local rule can close part of it.

- **P1.** The interaction in §59.6 is positive: under a Dale genome the lifetime sign flip
  is worth more, not less, because it becomes the only remaining route to sign flexibility.
- **P2.** Effective-space credit (C6e, C10e) helps more under Dale than under free signs.
- **P3.** The genome-Dale main effect is larger for C6 than for C1, because C1's credit
  does not depend on being able to invert a synapse.
- **P4 (mechanism).** Under free signs, the sign flips concentrate on edges into the ROOT
  from the two inputs; latent-to-latent edges cannot flip at all under ReLU. A Dale circuit
  must therefore reach an opposite-sign coefficient through a disynaptic inverter
  (`input -> inhibitory latent -> target`). Champions evolved under Dale should contain
  more such paths than free-sign champions.

Predictions are reported as measured, not as pass/fail conditions on the gate.

### 59.8 Acceptance criteria

An enforcement gate must pass before any accuracy number is read:

1. every Dale arm's champions are column-uniform, with the type vector logged for each;
2. every Dale arm's `W >= 0` after every update;
3. at least one free-sign arm actually contains mixed-sign columns, so the contrast is not
   vacuous;
4. the two published cells of §59.6, re-run at the same seed and settings, reproduce
   73.7% and 60.3%;
5. zero diverged lifetimes.

### 59.9 Tests

Beyond §40's invariants: the `excitatory_fraction` generalisation reproduces `signsFor`
draw for draw at 0.5; `daleProject` preserves `nnz`; column uniformity holds for every
member of every generation of a real Mode II run, with no two members sharing a type-vector
array (the whole-neuron flip writes `S[q]` in place, so aliasing would let a child rewrite
the elite's types with no mask edit to show for it); no registry rule ever inverts an
effective sign on a Dale genome, checked after every update; and the teeth test, that the
verbatim legacy arm reproduces a stored Dale fixture bit-exactly, that its inversions are
numerous, and that the projected arm on the same inputs has none and diverges.

### 59.10 Diagnostics

Per lifetime: floor hits and discarded magnitude split by presynaptic type; excitatory and
inhibitory weight mass. Per champion: the type vector, the excitatory fraction of live
synapses, the sign of the instructive synapse `M[OUT][ROOT]`, and, under Dale, the type of
the ROOT neuron whose entire fan-out that sign now commits.

### 59.11 Measured limitation: the E/I ratio does not persist

The `excitatory_fraction` parameter sets the FOUNDING population's neuron types and nothing
more. `mutateProt`'s Dale branch flips a whole neuron chosen uniformly, so the operator is
symmetric and its stationary distribution is 50/50; over 200 generations the population
relaxes there from any starting point. Measured: an 80% excitatory initialisation ends at
44% to 54% excitatory neurons in every arm, including `frozen`, which has no learning at
all. Excitatory and inhibitory out-degrees stay within 10% of each other, so this is
neuron-level drift and not edge redistribution.

Consequently an `excitatory_fraction` arm tests a FOUNDER EFFECT, not a sustained ratio,
and this design cannot answer whether a cortical 4:1 ratio helps. Reporting it as a ratio
result would be wrong. Holding a ratio needs a ratio-preserving operator, for instance a
type SWAP between one excitatory and one inhibitory neuron in place of the free flip, or a
selection term on the ratio itself. Either is a change to the mutation operator and
therefore outside this section.

### 59.12 Deferrals

Mode III transfer between Dale and free-sign champions, a developmental factorial under
Dale, §37 robustness probes on Dale champions, and a current-space reallocation rule that
converts a forbidden per-synapse sign flip into a Dale-legal redistribution across a
receiver's excitatory and inhibitory inputs. The last of these is the most promising
untried design and should be the next rule added.
