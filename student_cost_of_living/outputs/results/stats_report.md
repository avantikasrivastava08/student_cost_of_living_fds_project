# CampusPulse - Statistical Analysis Report

Sample: 71 students with valid expenditure (80 unique records; 1 extreme outlier excluded). Significance level alpha = 0.05.

## 1. Descriptive statistics

| variable       |   n |     mean |   median |     mode |      std |   skewness |   shapiro_p | normal_at_5pct   |
|:---------------|----:|---------:|---------:|---------:|---------:|-----------:|------------:|:-----------------|
| allowance      |  64 | 8765.62  | 8500     | 6000     | 3786.95  |      0.176 |       0.777 | True             |
| expenditure    |  71 | 8462.03  | 8000     | 4000     | 4447.95  |      0.57  |       0.033 | False            |
| spending_ratio |  63 |    1.082 |    0.889 |    0.833 |    0.683 |      3.808 |       0     | False            |
| balance        |  64 |  -37.5   | 1000     | 1000     | 3230.63  |     -0.863 |       0     | False            |

Shapiro-Wilk p-values below 0.05 mean the variable is not normally distributed, so each parametric test below is paired with a non-parametric cross-check.

## 2. Confidence intervals (95%)

The mean monthly expenditure is Rs 8,462; the 95% t-interval is Rs 7,409 to Rs 9,515 (bootstrap: Rs 7,454 to Rs 9,513).

## 3. Probability calculations

- P(expenditure > allowance) - empirical: 0.297
- P(expenditure > 10000) - empirical: 0.282
- P(expenditure > 10000) - Normal model: 0.365
- P(5000 <= expenditure <= 10000) - empirical: 0.521
- P(5000 <= expenditure <= 10000) - Normal model: 0.417
- Standard error of the mean (sampling distribution): 527.875

## 4. Hypothesis tests

**Paired t-test (one-tailed): expenditure vs allowance**  
H0: mean(expenditure) <= mean(allowance); H1: mean(expenditure) > mean(allowance) (one-tailed).  
t = 0.093, p = 0.4632 -> **Fail to reject H0** at 5%. Effect size (Cohen's d (paired)) = 0.01. Wilcoxon signed-rank (one-tailed) p = 0.8346. Non-parametric check agrees.  
_mean difference = 38 Rs_

**One-sample t-test (two-tailed): spending ratio vs 1**  
H0: mean spending ratio = 1; H1: mean spending ratio != 1 (two-tailed).  
t = 0.952, p = 0.3448 -> **Fail to reject H0** at 5%. Effect size (Cohen's d) = 0.12. Wilcoxon signed-rank p = 0.0615. Non-parametric check agrees.  
_mean ratio = 1.08_

**Independent t-test: Hostel vs Flat expenditure**  
H0: mean expenditure(Hostel) = mean expenditure(Flat); H1: mean expenditure(Hostel) != mean expenditure(Flat) (two-tailed).  
Welch t = -4.287, p = 0.0002 -> **Reject H0** at 5%. Effect size (Cohen's d) = -1.43. Mann-Whitney U p = 0.0001. Non-parametric check agrees.  
_Hostel mean = 6,602.86; Flat mean = 12,333.33_

**Independent t-test: Hostel vs PG expenditure**  
H0: mean expenditure(Hostel) = mean expenditure(PG); H1: mean expenditure(Hostel) != mean expenditure(PG) (two-tailed).  
Welch t = -2.976, p = 0.0062 -> **Reject H0** at 5%. Effect size (Cohen's d) = -0.80. Mann-Whitney U p = 0.0034. Non-parametric check agrees.  
_Hostel mean = 6,602.86; PG mean = 9,020.00_

**Independent t-test: Male vs Female expenditure**  
H0: mean expenditure(Male) = mean expenditure(Female); H1: mean expenditure(Male) != mean expenditure(Female) (two-tailed).  
Welch t = 1.518, p = 0.1352 -> **Fail to reject H0** at 5%. Effect size (Cohen's d) = 0.38. Mann-Whitney U p = 0.2236. Non-parametric check agrees.  
_Male mean = 9,454.84; Female mean = 7,763.64_

**Independent t-test: Bidholi vs Kandoli expenditure**  
H0: mean expenditure(Bidholi) = mean expenditure(Kandoli); H1: mean expenditure(Bidholi) != mean expenditure(Kandoli) (two-tailed).  
Welch t = -2.073, p = 0.0647 -> **Fail to reject H0** at 5%. Effect size (Cohen's d) = -0.80. Mann-Whitney U p = 0.0309. **Non-parametric check disagrees - interpret with caution.**  
_Bidholi mean = 7,996.67; Kandoli mean = 11,222.22_

**Independent t-test: Hostel vs Flat spending ratio**  
H0: mean spending_ratio(Hostel) = mean spending_ratio(Flat); H1: mean spending_ratio(Hostel) != mean spending_ratio(Flat) (two-tailed).  
Welch t = 0.526, p = 0.6015 -> **Fail to reject H0** at 5%. Effect size (Cohen's d) = 0.14. Mann-Whitney U p = 0.0579. Non-parametric check agrees.  
_Hostel mean = 1.05; Flat mean = 0.98_

**One-way ANOVA: expenditure across accommodation types**  
H0: all stay_group group means are equal; H1: at least one stay_group mean differs (two-tailed).  
F = 13.857, p = 0.0000 -> **Reject H0** at 5%. Effect size (eta squared) = 0.32. Kruskal-Wallis p = 0.0000. Non-parametric check agrees.  
_groups: Flat(n=18), Hostel(n=35), PG(n=10); excluded (n<5): Home, Other/Mixed_

**One-way ANOVA: expenditure across course groups**  
H0: all course_group group means are equal; H1: at least one course_group mean differs (two-tailed).  
F = 0.073, p = 0.9744 -> **Fail to reject H0** at 5%. Effect size (eta squared) = 0.00. Kruskal-Wallis p = 0.9649. Non-parametric check agrees.  
_groups: B.Des(n=12), B.Pharma(n=11), BBA(n=14), BTech(n=33)_

**One-way ANOVA: expenditure across years of study**  
H0: all year_label group means are equal; H1: at least one year_label mean differs (two-tailed).  
F = 7.545, p = 0.0002 -> **Reject H0** at 5%. Effect size (eta squared) = 0.26. Kruskal-Wallis p = 0.0002. Non-parametric check agrees.  
_groups: Year 1(n=15), Year 2(n=25), Year 3(n=16), Year 4(n=12)_

**Pearson correlation: allowance vs expenditure**  
H0: rho = 0; H1: rho != 0 (two-tailed).  
r = 0.688, p = 0.0000 -> **Reject H0** at 5%. Effect size (r squared) = 0.47. Spearman p = 0.0000. Non-parametric check agrees.  
_Pearson r = 0.69; Spearman rho = 0.70_

**Pearson correlation: age vs expenditure**  
H0: rho = 0; H1: rho != 0 (two-tailed).  
r = 0.331, p = 0.0055 -> **Reject H0** at 5%. Effect size (r squared) = 0.11. Spearman p = 0.0000. Non-parametric check agrees.  
_Pearson r = 0.33; Spearman rho = 0.49_

**Pearson correlation: year vs expenditure**  
H0: rho = 0; H1: rho != 0 (two-tailed).  
r = 0.485, p = 0.0000 -> **Reject H0** at 5%. Effect size (r squared) = 0.24. Spearman p = 0.0000. Non-parametric check agrees.  
_Pearson r = 0.49; Spearman rho = 0.51_

**Pearson correlation: allowance vs spending_ratio**  
H0: rho = 0; H1: rho != 0 (two-tailed).  
r = -0.308, p = 0.0141 -> **Reject H0** at 5%. Effect size (r squared) = 0.09. Spearman p = 0.4615. **Non-parametric check disagrees - interpret with caution.**  
_Pearson r = -0.31; Spearman rho = 0.09_

**Chi-square: accommodation vs gender**  
H0: stay_group and gender are independent; H1: stay_group and gender are associated (two-tailed).  
chi-square = 11.674, p = 0.0199 -> **Reject H0** at 5%. Effect size (Cramer's V) = 0.43.  p = nan.   
_50% of cells have expected count < 5 (result unreliable)_

**Chi-square: accommodation vs campus**  
H0: stay_group and campus are independent; H1: stay_group and campus are associated (two-tailed).  
chi-square = 13.230, p = 0.0102 -> **Reject H0** at 5%. Effect size (Cramer's V) = 0.44.  p = nan.   
_70% of cells have expected count < 5 (result unreliable)_

**Chi-square: course vs accommodation**  
H0: course_group and stay_group are independent; H1: course_group and stay_group are associated (two-tailed).  
chi-square = 14.890, p = 0.2475 -> **Fail to reject H0** at 5%. Effect size (Cramer's V) = 0.27.  p = nan.   
_75% of cells have expected count < 5 (result unreliable)_

**Chi-square: gender vs spending behaviour**  
H0: gender and spending_category are independent; H1: gender and spending_category are associated (two-tailed).  
chi-square = 2.550, p = 0.2794 -> **Fail to reject H0** at 5%. Effect size (Cramer's V) = 0.21.  p = nan.   
_17% of cells have expected count < 5_

## 5. Caveats

- Small samples (several groups have n < 10) give low power; non-significant results do not prove that groups are equal.
- Many tests were run; with alpha = 0.05 about 1 in 20 true-null tests would appear significant by chance, so treat borderline p-values cautiously.
- Results describe this sample of students, not the wider student population.
- Check the reporting period (monthly vs semester) of allowance and expenditure before quoting figures.
