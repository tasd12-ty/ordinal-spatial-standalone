# Perception Upper Bound Plan (Single-View / Multi-View)

## 1. Goal and Scope

Build a geometric observability upper bound that answers:

- From one image or multiple images, what relative constraints are **provably decidable**?
- Can we recover a canonical vectorized 3D scene from structured relative constraints?

Target setting in phase-1:

- Small scenes with `3-5` objects.
- Relative constraints only (no absolute metric scale requirement).
- Output supports direct comparison with VLM predictions.

## 2. Core Definition: Observability Upper Bound

Given observations and assumptions:

- Image set `I = {I_v}`
- Camera parameters per view `K_v, R_v, t_v`
- Geometric assumptions `A` (e.g., non-interpenetration, support/ground plane, cheirality)

Define feasible world set:

`W(I, K, R, t, A) = {S | S is consistent with all observations and assumptions}`

For any constraint expression `c(S) <= 0`:

- `entailed` (必真): `max_{S in W} c(S) <= 0`
- `refuted` (必假): `min_{S in W} c(S) > 0`
- `unknown` (不可判定): otherwise

This tri-valued semantics is the upper bound output.

## 3. Constraint Language (Structured Output)

Use one unified schema for binary/ternary/quaternary constraints.

```json
{
  "constraint_id": "q4_dist_ab_cd_lt",
  "arity": 4,
  "type": "distance_compare",
  "objects": ["A", "B", "C", "D"],
  "expression": "dist(A,B)-dist(C,D) <= -eps",
  "eps": 0.01,
  "status": "entailed",
  "margin": 0.12,
  "support_views": ["view_0", "view_2"],
  "assumption_profile": "A1",
  "solver_certificate": {
    "g_min": -0.36,
    "g_max": -0.12,
    "delta": 1e-4
  }
}
```

Recommended additional types:

- `axial_order`: `x(A)-x(B) <= -eps`, `y/z` variants
- `depth_order`: `z(A)-z(B) <= -eps`
- `distance_compare`: `d(A,B)-d(C,D) <= -eps`
- `size_compare`: `s(A)-s(B) <= -eps`
- `size_distance`: `d(A,B)-k*s(C) <= -eps`
- `angle_compare`: `angle(A,B,C)-angle(D,E,F) <= -eps`
- `topology`: disjoint/touch/overlap as inequality sets

## 4. Observation Model

### 4.1 Single-View

Extract from one image:

- Object masks / bboxes / keypoints.
- Occlusion cues (T-junction ordering).
- Contact/support cues.
- Camera intrinsics/extrinsics (if available).

Build per-object feasible geometry:

- Position `p_i in R^3`
- Scale parameter `s_i > 0`
- Optional orientation `o_i`

Key constraints:

- Reprojection consistency (bbox/mask envelope).
- Positive depth (cheirality).
- Visibility + occlusion order constraints.
- Non-interpenetration + support priors (if enabled).

### 4.2 Multi-View

Use all views jointly:

- Shared world variables `p_i, s_i, o_i`
- Per-view projection constraints
- Cross-view visibility consistency
- Optional triangulation priors / BA residual bounds

Effect:

- Shrinks feasible set `W`.
- Converts many single-view `unknown` constraints into `entailed/refuted`.

## 5. High-Order Constraint Extraction (No Template Pruning in Phase-1)

For `n` objects:

- Binary candidates: `O(n^2)`
- Ternary candidates: `O(n^3)`
- Quaternary candidates: `O(n^4)`

Phase-1 can enumerate all candidates for `n<=5`.

Examples:

- Quaternary distance comparison:
  `c = ||p_A-p_B||^2 - ||p_C-p_D||^2`
- Size-distance:
  `c = ||p_A-p_B||^2 - (k*s_A)^2`

For each candidate, run min/max optimization over `W` and assign tri-valued status.

## 6. Solving Strategy (Provable First, Practical Second)

Two-tier solver design:

1. Practical layer (fast):
- Nonlinear constrained optimization with multi-start.
- Gives candidate bounds quickly.

2. Certification layer (upper-bound correctness):
- Delta-complete SMT / interval branch-and-bound / global NLP solver.
- Produces certified `g_min, g_max` intervals and numerical `delta`.

Decision rule:

- Only certified intervals can mark `entailed/refuted`.
- Otherwise downgrade to `unknown`.

## 7. Closure and Consistency

After local decisions, apply global closure:

- Antisymmetry: `A<B` implies not `B<A`.
- Transitivity for compatible families.
- Contradiction detection and repair-by-unknown.

Output:

- Consistent constraint hypergraph.
- Each edge has status + margin + certificate.

## 8. From Structured Constraints to Vectorized Scene

### 8.1 Variables

`x = {p_i, s_i, o_i}` for all objects.

### 8.2 Compile constraints

Translate each structured constraint to inequalities:

- hard constraints for `entailed`
- optional soft penalties for noisy constraints (if needed)

### 8.3 Gauge fixing (remove ambiguity)

Relative constraints are invariant to translation/rotation/scale.
To obtain a canonical vector scene:

- fix one anchor: `p_1 = (0,0,0)`
- fix one axis direction using another object pair
- fix one reference distance to `1`

### 8.4 Canonical reconstruction

Solve:

- Feasibility: find any `x` satisfying hard constraints.
- Canonical objective: minimize `sum ||p_i||^2 + lambda*sum s_i^2`.

Output:

- `canonical_scene_vector`
- `per-variable feasible interval` (`min/max`) via bound optimization
- reconstruction confidence from interval widths

## 9. VLM-Comparable Evaluation Layer

Upper-bound output is directly comparable to VLM if both use same schema and label space.

### 9.1 Unified answer space

For each query:

- `entailed` -> expected answer `true`
- `refuted` -> expected answer `false`
- `unknown` -> expected answer `unknown/abstain`

### 9.2 Metrics

- `Decidable Accuracy`: accuracy on entailed+refuted subset.
- `Unknown Abstention`: abstention correctness on unknown subset.
- `Constraint Violation Rate`: logical inconsistency in VLM outputs.
- `Upper-Bound Gap`: gap to perfect score on decidable subset.

### 9.3 Round-trip consistency

Optional but useful:

1. VLM predicts constraints.
2. Reconstruct canonical scene from VLM constraints.
3. Re-evaluate constraints from reconstructed scene.
4. Score self-consistency and geometric validity.

## 10. Assumption Profiles

Define profiles explicitly to avoid mixing levels:

- `A0` minimal projective geometry (weakest assumptions).
- `A1` + gravity/ground/support.
- `A2` + non-interpenetration + tighter shape priors.

Report all metrics by assumption profile.
This prevents overstating the upper bound.

## 11. Integration Plan for Current Repository

Suggested incremental modules:

1. `dsl/`:
- Add unified structured constraint schema with tri-valued status and certificates.

2. `generation/`:
- Add observability candidate generator for high-order constraints.

3. `reconstruction/`:
- Add certified bound evaluator (`min/max over W`).
- Extend solver to support gauge fixing and interval outputs.

4. `evaluation/`:
- Add upper-bound specific metrics:
  `decidable_accuracy`, `unknown_abstention`, `violation_rate`, `upper_bound_gap`.

5. `tasks/`:
- Add task entrypoints:
  `single_view_upper_bound`, `multi_view_upper_bound`, `constraint_to_vector_scene`.

## 12. Minimal Execution Milestones

### M1 (single-view, 3 objects)

- Implement `A1` profile.
- Support binary + quaternary distance constraints.
- Output tri-valued structured constraints.

### M2 (single-view, 5 objects)

- Add size-distance and angle-based constraints.
- Add certification fallback (`unknown` if uncertified).

### M3 (multi-view, 3-5 objects)

- Joint multi-view feasible set.
- Compare unknown ratio drop from single-view to multi-view.

### M4 (VLM benchmark interface)

- Schema-aligned query generation + scoring pipeline.
- Report upper-bound gap by constraint type and arity.

## 13. Risks and Guardrails

Main risks:

- Numeric instability in nonconvex solving.
- False certainty from non-certified local optimum.
- Ambiguity leakage when gauge is not fixed.

Guardrails:

- Certified min/max for status claims.
- Automatic downgrade to `unknown` on solver uncertainty.
- Always report assumption profile and solver certificate.

## 14. Deliverables

Primary outputs per scene:

1. `upper_bound_constraints.json`
- Tri-valued structured constraints with certificates.

2. `canonical_scene.json`
- Canonical vectorized scene + interval bounds.

3. `upper_bound_eval.json`
- VLM-comparable metrics and consistency reports.

This creates a full closed loop:

`image(s) -> observability upper bound constraints -> canonical vector scene -> comparable evaluation against VLM`.
