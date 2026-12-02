# CampusPulse - Key Insights

**1. Typical spending.** Average reported expenditure is Rs 8,462 (95% CI Rs 7,409 to Rs 9,515), median Rs 8,000, based on 71 students.

**2. Accommodation matters.** Flat students spend the most (Rs 12,333 on average) and Hostel students the least (Rs 6,603). Expenditure differs across accommodation types (ANOVA p < 0.001, eta squared = 0.32). Hostel vs Flat: p < 0.001, Cohen's d = 1.43 (large effect).

**3. But mostly through allowance.** Hostel and Flat students do not clearly differ in the share of allowance they spend (spending ratio test p = 0.602; non-parametric p = 0.058). Their expenditure gap largely reflects the allowance gap, so accommodation type and allowance are entangled in this sample.

**4. Allowance drives expenditure.** Allowance and expenditure are strongly correlated (Pearson r = 0.69, p < 0.001). Each extra Rs 1,000 of allowance is associated with about Rs 783 more expenditure.

**5. Budget behaviour.** On average students spend roughly what they receive (paired one-tailed test p = 0.463), but individuals differ: 30% spend more than their allowance, 17% spend under 80% of it and 29% spend over 105%.

**6. Spending grows with year of study.** Average expenditure rises from Rs 4,907 in year 1 to Rs 11,875 in year 4 (ANOVA p < 0.001). Allowance also rises with year, so this is likely linked to allowance rather than year itself.

**7. No detectable difference.** No statistically significant expenditure difference was found by gender (p = 0.135) or course (p = 0.974). With these small groups, that is absence of evidence, not proof of equality.

**8. Campus (inconclusive).** Kandoli students spend more on average (Rs 11,222 vs Rs 7,997 at Bidholi), but the smaller campus has only 9 students. Welch t-test p = 0.065, Mann-Whitney p = 0.031; the tests disagree about significance, so treat this as unconfirmed.

**9. Behaviour clusters.** K-Means (k = 3, silhouette = 0.51) found: 37 students: Low-spend, balanced (avg allowance Rs 7,189, spend Rs 5,984); 21 students: High-spend, balanced (avg allowance Rs 12,952, spend Rs 13,000); 5 students: High-spend, over-budget (avg allowance Rs 4,600, spend Rs 13,000). The small over-budget group spends far more than its allowance - worth checking whether these students have other funding sources (e.g. parents paying rent directly) or entry errors.

**10. Predicting expenditure.** The deployed Random Forest predicts expenditure with a cross-validated MAE of Rs 2,350 and R-squared of 0.29, versus MAE Rs 3,640 for always guessing the mean. A simple Linear Regression (allowance only) model performs about as well (RMSE Rs 3,421), which means the extra variables add little beyond allowance. Treat it as an exploratory estimate, not a reliable predictor.

**11. Data quality.** 85 records were reduced to 80 after removing 5 exact duplicates; 1 extreme expenditure outlier (STU017: Rs 60,000 vs allowance Rs 5,000) was excluded from modelling. Missing values remain in gender (8), allowance (8) and expenditure (8).

## Recommendations

- Confirm whether allowance and expenditure are monthly or per-semester before publishing any figures.
- Collect more responses (especially Kandoli, Home and PG students) - groups under 10 limit statistical power.
- Add a question on other funding sources (rent paid by parents, scholarships) to explain over-budget students.
- Record gender and allowance for every respondent; they have the most missing values.

_All findings describe this sample only; sample sizes are small and results are exploratory._