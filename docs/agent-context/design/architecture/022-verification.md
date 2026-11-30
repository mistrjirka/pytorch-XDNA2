### Verification

- Planner: equivalence tests on captured zoo graphs during B1-B3 (same placement/stages/submissions), then pure partition tests (backward tail + dW + Adam fit together, a real overflow forces a cut, a data-path conflict forces a cut with its reason, an unused engine is absent, steady-step wrap-around counted).
- Catalogue: a test that a new entry (for example Linear) needs no planner code change: only catalogue data and its engine.
- Hardware: full regression (`regress.sh`) and quick_check after every B step. All cached keys prebuilt first after a design change.
- Training: run_lazy_* tests, acc_variants (linear activations within 0.2 pp of graph off) after each family moves.
- No speed verdict before Phase E.

