# Demo Model vs Notebook Model: Comparison & Alignment Guide

Date: 2025-09-25

## Summary (TL;DR)
- Notebook (periorbital): ≈98.65% (6-fold CV, RF=200 trees, 52 features)
- Demo (recent runs): ≈89–91% (6-fold CV, RF default or 100 trees)
- Gap drivers: parameters, preprocessing parity, feature set parity, shuffling/seed.

## Side-by-side configuration
| Aspect | Notebook | Demo (current) | Alignment |
|---|---|---|---|
| Dataset | periorbital | periorbital | ensure identical split and label order |
| Resize | fixed (implicit) | 256×256 | keep 256×256 |
| Preprocess (GLCM) | RGB→Gray | RGB→Gray | already aligned |
| Preprocess (Color) | RGB→HSV (S,V bins=16) | HSV extractor | ensure bins=16, channels=[1,2] |
| Features | 20 GLCM + 32 Color | flexible | fix to 52 features |
| Classifier | RF (n_estimators=200) | RF (often 100) | set 200 |
| CV | Stratified K=6 | Stratified K=6 | set shuffle=True, random_state=220 |
| Shuffle seed | 220 | variable | set 220 everywhere |

## What to change in demo to match notebook
1) RandomForest: set `n_estimators=200`, `random_state=0`.
2) Cross-validation: `StratifiedKFold(n_splits=6, shuffle=True, random_state=220)`.
3) Shuffle before CV: `shuffle(X, y, random_state=220)`.
4) Feature extractors: use 20 GLCM (dist=1, angles=[0,45,90,135], energy instead of ASM naming) + 32 color (S,V; bins=16).
5) Keep identical label ordering and mapping.

## Expected outcome
After aligning the above, demo accuracy should move from ~90% toward ≥96–98% (dataset-dependent).

## Verification checklist
- [ ] GLCM features dimension = 20
- [ ] Color features dimension = 32 (16+16)
- [ ] Total features = 52
- [ ] RF trees = 200
- [ ] 6-fold CV with shuffle + seed=220
- [ ] Mean accuracy ≥ 96%

## References
- examples/Indonesian Ethnicity Recognition.ipynb
- ml_training/core/feature_extractors.py
- tests/solid/test_solid_feature_sets.py (CV and results JSON)

