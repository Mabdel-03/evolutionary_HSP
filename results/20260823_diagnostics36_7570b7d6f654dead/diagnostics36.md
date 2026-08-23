# Developmental diagnostics (spec §36) — candidateA config, 24 lifetimes

- prune events: 252; takeover events: 241
- §36.2 weakening precedes deletion (mean over prune events, aligned to the deletion check, oldest->newest of the last 5 checks):
  - stability score: 0.127 -> 0.084 -> 0.062 -> 0.064 -> 0.068
  - magnitude:       0.209 -> 0.241 -> 0.265 -> 0.253 -> 0.244
  - winner margin at the target: 0.292 -> 0.366 -> 0.320 -> 0.333 -> 0.332
- §36.4 branch-specificity: 82% of senders that lost a branch kept at least one other branch alive — deletion is branch-level, not neuron-level.
- §36.3 takeover redistribution conserves R = rho*lostMagnitude exactly: max |sum(recipients) - R| = 5.55e-17 over 241 events.
