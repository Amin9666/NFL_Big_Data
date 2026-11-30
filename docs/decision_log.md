# Decision Log

| Date | Decision | Alternatives considered | Reason |
|------|----------|-------------------------|--------|
| 2026-11-13 | Scope: WRs and CBs; short shuttle, 3-cone, 40-yard dash | All positions / all drills | Competition brief encourages a single position group or drill |
| 2026-11-30 | Repo follows course structure (data/, notebooks/, src/, models/, results/) | Kaggle-notebook-only layout | Must satisfy course submission and Kaggle submission |
| 2026-11-30 | Holdout 20% of players + nested repeated CV (5x10 outer, 3 inner) on the rest | Single train/val/test split | Small n; one split gives high-variance estimates |
| 2026-11-30 | Course report compares baseline, linear, ridge, RF, GBM; Kaggle writeup leads with the simplest model that is not beaten | Only simple model / only complex models | Course requires multi-model comparison; build plan requires complexity only if justified |
| 2026-11-30 | Primary metric RMSE, plus Spearman for ranking | R² only | RMSE is in outcome units (yards); Spearman matches the scouting use case of ranking players |
| 2026-11-30 | Data downloaded (9 CSVs, 2.1 GB). Link key is `nfl_id` across all files. Game data: 2023-2025, REG/PRE/POST; REG only used. | | |
| 2026-11-30 | GATE FAILED for shuttle/3-cone: WR shuttle 20, 3-cone <24, all three 11; CB shuttle 14, all three 8 (players with tracked drill and >=50 regular-season plays) | | Below ~30 per position. 40-yd dash passes (WR 62, CB 34). Position skill drills pass (WR 68, CB 40). Scope change pending user decision. |
| 2026-11-30 | WR outcome available directly: `player_play.separation_at_pass_forward` (non-null on 87.6% of WR routes) | Compute separation at break from tracking | Provided column is vendor-computed; break-point version can be derived later as a robustness check |
| 2026-11-30 | Combine inputs changed to 40-yd dash + position skill drills (user approved) | Shuttle/3-cone + 40 | Shuttle/3-cone failed the ~30-player gate; skill drills contain real cuts and link 68 WR / 40 CB |
| 2026-11-30 | Savitzky-Golay smoothing, window 5, polyorder 2 | Moving average; raw vendor `s` | Peak-preserving; smoothed top speed differs from vendor `s` by median +0.02 yd/s (p5 -0.04, p95 +0.14) |
| 2026-11-30 | Movement-score z-scores re-standardized after cross-drill averaging | Raw average of z-scores | Averaging over ~8-13 drills shrank cut-metric SD to ~0.3-0.4, letting the 40 dominate |
| 2026-11-30 | Outliers flagged (`outlier_flag`, any |z|>3), not removed | Drop | Build plan: flag, don't silently delete |
| 2026-11-30 | WR target = separation at pass forward minus route x man/zone mean | Raw separation | Route mix is a strong confounder (a go route and a curl have different typical separation) |
| 2026-11-30 | CB target derived from tracking: CB matched to nearest tracked opposing route runner at snap; trail gain over 0.5 s after receiver's sharpest cut | "Distance trailed" vs. any receiver | Game tracking covers only the 510 drafted players (~1.3 per play), so most covered receivers are untracked. 984 matched plays; 165 dropped where gap at break > 5 yd (likely mismatched pair) |
| 2026-11-30 | CB min plays = 10 (WR stays 50) | 50 | Only 32 CBs have >=10 matched plays. Final CB n = 27, below the ~30 gate; flagged as a limitation |
| 2026-11-30 | Missing features (no tracked 40) imputed with training-fold median inside the model pipeline | Drop players | Keeps n; imputer never sees held-out players |
| 2026-11-30 | RESULT: WR movement score vs sep_over_expected r=0.12 (95% CI -0.11, 0.34), n=68. No model beats the mean baseline in nested CV. | | Reported as a null result, not tuned away |
| 2026-11-30 | RESULT: CB movement score vs trail_gain r=0.43 (95% CI -0.04, 0.75), n=27, sign opposite to expectation. RF 5% better than baseline in CV but worse on 6-player holdout. | | Possible confounding by assignment (better athletes shadow better receivers); investigate in Phase 3 |
| 2026-11-30 | CB confounding check: play-level OLS of trail gain on receiver quality (receiver's mean sep over expected), receiver draft pick, gap at snap, gap at break (SEs clustered by CB) | Team/scheme fixed effects | n=27 CBs across many teams; too few per team for fixed effects |
| 2026-11-30 | RESULT: adjustment barely moves CB r (0.43 -> 0.41). Higher-scoring CBs do face better receivers (r=0.36, CI 0.05-0.63), but the play model explains only 2.5% of trail-gain variance | | Assignment is a partial, not full, explanation |
| 2026-11-30 | RESULT (sensitivity): WR r stays 0.06-0.16 across smoothing windows 3-9 and min plays 25-200; CIs always include 0. CB r ranges -0.01 to 0.43 across min plays 5-20 | | CB finding is threshold-dependent and should be reported as not robust |
| 2026-11-30 | Leave-one-out: dropping top speed takes WR r from 0.12 to 0.03; top speed is the only WR component with any signal (r=0.25) | | Suggests a speed-only score for the Kaggle writeup; to discuss |

## Open items (VERIFY)
- Kaggle rules: eligibility wording for Undergraduate/Graduate track
- Kaggle rules: whether external data is allowed
- Dataset file list, row counts, linking player ID
