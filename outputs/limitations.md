# Stage 6 – Limitations and sensitivity

The numbers below come from script outputs. Where a row names a source, the number can be checked there.

## 1. Headline: the level is uncertain; the ranking is fairly stable, but its accuracy is untested

| Quantity | Result | Source |
|---|---|---|
| Citywide car-driven share, main model | 35.4% (24,319 children) | stage3_log |
| Same, middle 90% of Monte Carlo draws (λ, d50 and scale drawn jointly; not a confidence interval) | 7.9% – 54.1% (p50 29.6%) | stage6_log |
| Main driver of the level | d50 (Spearman with share −0.776), then λ (+0.620); scale negligible (+0.046) | stage6_log |
| Postcode-rank Spearman vs main across draws | median 0.930, p5 0.828, min 0.743 | stage6_log |
| Main top-10% postcodes that stay top-10% in ≥ 90% of draws | 64.2% | stage6_log |
| Width of the postcode 5th–95th percentile range (children-weighted) | median 47.0 pp | stage6_log |

**Interpretation**

- The postcode ranking changes less than the level across our scenarios. No postcode-level data can confirm that it is right. The level is not identified, because no input identifies d50.
- Changing one assumption at a time (stage6_log, `sensitivity_one_at_a_time.csv`):
  - λ and d50 move the total by 15–23 pp, but keep the postcode ranking (Spearman 0.84–0.93).
  - Power decay adds 4.4 pp (ranking Spearman 0.906). Route detour 1.3, g(d) steepness, capacity weight, capacity cap, all-through share and age fractions move the total by under 2 pp, and the ranking Spearman stays at or above 0.96.
- **Caveat.** This stability is the model agreeing with itself. It is not accuracy. Against the survey, the school ranking is only Spearman 0.50 (Stage 4).
- The Monte Carlo median (29.6%) is below the main value because the d50 range (500–2,000 m) lies mostly above the main 1,000 m. The ranges are judgement calls (A27).

## 2. Limitations, most important first

| # | Limitation | Evidence | Likely direction | What would fix it |
|---|---|---|---|---|
| L1 | The walk/drive threshold g(d) is assumed, not estimated, and the choice was not blind: the published 35.4% was already known | d50 changes the total from 53.0% (500 m) to 12.2% (2,000 m). The match with 35.4% is not evidence | Unknown | Pupil-level mode data, or an external benchmark agreed with the client (not the validation survey) |
| L2 | Attendance depends only on distance and capacity; one λ for all schools | Cut-off Spearman −0.06; oversubscription AUC 0.475; λ weakly identified (folds choose 550 vs 1,000 m) | Unknown: it was not tested, and the cut-off comparison is not like for like | Admissions data (applications, preferences); school-specific attractiveness tuned on held-out schools |
| L3 | Admission rules, including faith criteria, are not modelled | Catholic schools: error −0.167 [−0.234, −0.101]. Whether admissions cause this was not tested | Under-estimates car use at these schools. This is a possible proxy risk, not proof of discrimination | Admissions data and pupil catchments; see fairness_method.md |
| L4 | Too little spread between schools | sd of prediction 0.072 vs 0.177 observed; error falls with catchment car access (Spearman −0.396) | Over-estimates at schools with low-car catchments, under-estimates at schools with high-car catchments (car access is only a rough income proxy) | Car access of households **with children** (census table by household composition), not of all households |
| L5 | car_rate is for all households | Car table covers all households, including students and older people | May under-state car access for families with children (not tested) | As L4 |
| L6 | Equal split of OA children across postcodes | Up to 139 postcodes in one OA (stage1) | Smears children into non-residential postcodes; the OA total is right | Postcode-level household counts (e.g. address base) |
| L7 | Census 2021 ages used for school year 2024/25 | Estimate / primary roll = 0.934 (stage3) | The estimate is about 7% below the rolls. Changes in cohort size and pupils from outside the area are possible reasons, but they were not tested | Mid-year population estimates for 2024 |
| L8 | Only the 225 listed schools; Leeds boundary ignored | 2,637 children in WF and 787 in BD postcodes (stage6_log, part C); 117 children live > 2 km from the nearest listed school | All children are assigned to a listed school, even if they attend one that is not on the list | School lists for neighbouring authorities |
| L9 | Independent, special and home-educated children not separated | All estimated children go to state primary schools | Overstates state-school pupils slightly | Independent and SEN school rolls |
| L10 | Straight-line distance | A route detour of 1.3 changes the total by +1.9 pp and keeps ranking Spearman at 0.961 | Small | Network distances (OSRM) |
| L11 | We have survey counts for one year and do not know how they were collected | The median of survey pupils divided by the roll is 1.01 (stage4) | Good coverage, but collection errors and changes over time are unknown | Survey method notes; more survey years |
| L12 | Trip chaining, siblings, and parents driving on to work are not modelled | — | Unknown | Out of scope |
| L13 | No brief available; definitions of Method 1/2 and the target are our own | — | — | Check against the brief once it arrives |
| L14 | The fit to school rolls is mostly circular, so it is not evidence of accuracy | Capacity alone: correlation 0.929, RMSE 50.1. Full model: 0.884, RMSE 66.6. The cap is set by the roll for 60 of 218 schools (stage3_log) | Makes Method 2 look better than it is if quoted alone | Pupil-level data on which schools children attend |

## 3. How the estimates can be used

1. Use them only as a prototype for exploring differences between areas. **They are not ready for pricing**, either as counts or as a ranking.
2. Always show the scenario range with the estimates: `estimates_postcode_uncertainty.csv` gives p5/p50/p95 per postcode and the share of draws in which the postcode is top-10% risk.
3. If an absolute level is needed, anchor d50 on an external source agreed with the client. If the 2025 survey is used for this, hold out half of the schools and report the result on the other half (prompt constraint 1).
4. Monitor errors by school denomination and by car-access quintile at every refresh (Stage 5).
