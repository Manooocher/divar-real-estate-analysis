# Hypothesis Testing Report
## Divar Real Estate Dataset — Statistical Analysis

---

## Shared Protocol (Applied to All 4 Hypotheses)

Before running any test, we followed a principled 5-step workflow:

1. **Define H₀ and H₁** — clearly state the null and alternative hypotheses
2. **Check normality** — Shapiro-Wilk test + Q-Q plot on a 500-sample subset
3. **Choose the test** — if non-normal → Mann-Whitney U (non-parametric); if normal → t-test
4. **Report p-value + CI** — significance threshold α = 0.05
5. **Report effect size** — rank-biserial r (for Mann-Whitney) and Cohen's d

> **Why effect size matters:** With n = 655,608 rows, almost any difference becomes
> statistically significant. Effect size tells us whether the difference is
> *practically meaningful*, not just mathematically detectable.
>
> Interpretation guide:
> | r value | Meaning |
> |---------|---------|
> | < 0.1 | Negligible |
> | 0.1 – 0.3 | Small |
> | 0.3 – 0.5 | Medium |
> | > 0.5 | Large |

> **Sampling strategy:** To avoid large-n bias inflating significance, we capped
> each group at **50,000 random samples** before running tests.

---

## Hypothesis 1 — Residential Size: Metropolis vs Small City

### Setup

| | Value |
|---|---|
| **Data** | `building_size` — residential listings only (`cat2_slug` contains `residential`) |
| **Groups** | `city_tier = metropolis` vs `city_tier = small_city` |
| **H₀** | μ_metropolis ≥ μ_small_city |
| **H₁ (one-tailed)** | μ_metropolis < μ_small_city |
| **Test** | Mann-Whitney U (`alternative='less'`) |

### Results

| Metric | Metropolis | Small City |
|--------|-----------|------------|
| n (sampled) | 50,000 | 50,000 |
| Median | 100.0 m² | 125.0 m² |
| Mean | 184.2 m² | 448.5 m² |

```
Shapiro p-value: metropolis = 0.000 | small_city = 0.000 → non-normal → Mann-Whitney U

Mann-Whitney U statistic : 941,732,024.5
p-value (one-tailed)     : < 2.2e-308 (effectively 0)
Effect size (r)          : 0.247  → Small-to-Medium
Cohen's d                : -0.244
```

### Interpretation

**H₁ is supported.** The dataset confirms the hypothesis: residential properties
in metropolises have significantly smaller floor areas than those in small cities.

However, the effect size r = 0.247 is **small-to-medium**, which warrants caution.
The extremely large difference in means (184 m² vs 449 m²) is heavily driven by
**outliers in small_city listings** — specifically villa and garden-house listings
in rural and northern Iran (Chamestan, Nur, Nowshahr) that pull the mean far above
the median. The median gap (100 m² vs 125 m²) is more representative and
still confirms the directional hypothesis, but with a more modest magnitude.

> **Key takeaway:** The hypothesis is statistically supported, but the effect is
> small-to-medium. The story is: city density forces smaller apartments, not that
> rural homes are dramatically larger across the board.

---

## Hypothesis 2 — "Older Homes Were Bigger"

### Setup

| | Value |
|---|---|
| **Data** | `building_size` — residential listings with `construction_year_clean` available |
| **Groups** | Built before 1396 vs built 1396 and later |
| **H₀** | μ_old ≤ μ_new |
| **H₁ (one-tailed)** | μ_old > μ_new |
| **Test** | Mann-Whitney U (`alternative='greater'`) |

> Levene's test: stat = 4.009, p = 0.045 → **unequal variance** confirmed →
> Mann-Whitney U is the appropriate choice (does not assume equal variance).

### Results

| Metric | Old (pre-1396) | New (1396+) |
|--------|---------------|-------------|
| n (sampled) | 50,000 | 50,000 |
| Median | 88.0 m² | 100.0 m² |
| Mean | 143.0 m² | 147.3 m² |

```
Mann-Whitney U statistic : 1,057,746,729.5
p-value (one-tailed)     : 1.0000  (no evidence for H₁)
Effect size (r)          : 0.154  → Small
Cohen's d                : -0.008  (near zero — negligible practical difference)
```

### Interpretation

**H₁ is NOT supported.** The dataset does not confirm the popular belief that
older homes were larger. In fact, the data shows the *opposite* directional trend:
newer homes have a slightly higher median (100 m² vs 88 m²).

This counterintuitive result can be explained by several factors:

- **Survivorship bias:** Older small homes are still listed; older large homes
  may have been demolished and replaced by apartment complexes.
- **Sample composition:** The dataset reflects *currently listed* properties,
  not the full housing stock — older listings skew toward smaller urban apartments.
- **Definitional nuance:** "Older homes" in major cities often means pre-reform
  apartment units (55–80 m²), while new construction outside city centers
  includes larger units.

> **Key takeaway:** The data rejects the hypothesis. Cohen's d ≈ 0 means the
> difference is practically negligible. The popular belief does not hold in this
> dataset — at least not for *currently listed* properties.

---

## Hypothesis 3 — Effect of Business Deed on Commercial Sale Price

### Setup

| | Value |
|---|---|
| **Data** | `price_value` — commercial sale listings only (`cat2_slug` contains `commercial`, `transaction_type = sale`) |
| **Groups** | `has_business_deed_bin = 1` vs `has_business_deed_bin = 0` |
| **H₀** | μ_with_deed = μ_without_deed |
| **H₁ (two-tailed)** | μ_with_deed ≠ μ_without_deed |
| **Test** | Mann-Whitney U (`alternative='two-sided'`) + Bootstrap CI |

> **Binary encoding fix:** The original `notna()` encoding was incorrect.
> `has_business_deed_bin` was rebuilt using `value == 'True'` logic, mapping
> only explicit `True` responses to 1 and everything else (False, NaN) to 0.

### Results

| Metric | With Deed | Without Deed |
|--------|----------|--------------|
| n | 14,127 | 17,836 |
| Mean price | 10.0 B Tomans | 8.6 B Tomans |
| 95% Bootstrap CI | [9.72B, 10.27B] | [8.41B, 8.85B] |
| Price difference | **+15.6%** | — |

```
Mann-Whitney U statistic : 134,443,677.0
p-value (two-tailed)     : 5.38e-25
Effect size (r)          : 0.067  → Negligible-to-Small
```

### Interpretation

**H₁ is supported statistically, but the effect is negligible in practice.**

Properties with a valid business deed sell for approximately **15.6% more** on
average (10.0B vs 8.6B Tomans), and the confidence intervals do not overlap —
confirming a real price premium.

However, effect size r = 0.067 falls in the **negligible** range, meaning that
while the difference is real and consistent, the business deed alone explains
very little of the price variance. Other factors — location, size, building
quality — dominate pricing far more than deed status.

> **Key takeaway:** Having a business deed *does* correlate with higher commercial
> prices (+15.6%), but this effect is small. Deed status is a signal, not a
> primary price driver. A buyer should not expect deed status alone to
> substantially change valuation.

---

## Hypothesis 4 — Luxury vs Non-Luxury Amenities and Price

### Setup

| | Value |
|---|---|
| **Data** | `price_value` — sale listings only |
| **Luxury amenities** | Pool, Sauna, Jacuzzi, Barbecue |
| **Non-luxury amenities** | Elevator, Parking, Warehouse, Balcony, Security Guard |
| **H₀** | Amenity presence has no effect on mean price |
| **H₁ (two-tailed)** | Amenity presence significantly changes mean price |
| **Test** | Mann-Whitney U × 9 tests + **Bonferroni correction** (α' = 0.05/9 ≈ 0.0056) |

> **Why Bonferroni?** Running 9 simultaneous tests raises the family-wise error
> rate to ~37% without correction. Bonferroni keeps it at 5%.

### Results

| Amenity | Type | n (with) | p (adjusted) | Effect r | Price diff | Significant |
|---------|------|----------|-------------|----------|------------|-------------|
| Parking | Non-luxury | 50,000 | < 1e-300 | **0.382** | +34.4% | ✓ |
| Elevator | Non-luxury | 50,000 | < 1e-300 | **0.359** | +36.6% | ✓ |
| Warehouse | Non-luxury | 50,000 | < 1e-300 | **0.320** | +20.0% | ✓ |
| Jacuzzi | Luxury | 1,538 | 1.07e-44 | 0.212 | +41.8% | ✓ |
| Balcony | Non-luxury | 50,000 | < 1e-300 | 0.210 | +7.6% | ✓ |
| Pool | Luxury | 2,569 | 2.62e-38 | 0.153 | +19.9% | ✓ |
| Sauna | Luxury | 1,005 | 1.54e-15 | 0.152 | +40.0% | ✓ |
| Security Guard | Non-luxury | 5,645 | 3.50e-35 | 0.102 | -26.0% | ✓ |
| Barbecue | Luxury | 5,584 | 4.56e-04 | 0.033 | -8.3% | ✗ |

### Interpretation

**Both parts of the hypothesis require nuanced answers:**

**Non-luxury amenities show the strongest effects** — Parking (r=0.382),
Elevator (r=0.359), and Warehouse (r=0.320) are all medium-effect-size
predictors of price. This makes sense: these are standard amenities in
mid-to-high-end urban apartments, and their presence strongly signals
building quality and location.

**Luxury amenities show mixed results:**
- Jacuzzi (+41.8%), Sauna (+40.0%), and Pool (+19.9%) all show significant
  positive price premiums, though with smaller sample sizes (n < 3,000).
- Barbecue is the only amenity that **fails** to reach significance after
  Bonferroni correction (p = 4.56e-04 > α' = 0.0056). This likely reflects
  the dual nature of barbecue listings: high-end urban penthouses *and*
  low-cost rural vacation rentals both advertise barbecues.

**Security Guard anomaly:** Security guard presence correlates with -26%
lower prices (r=0.102, significant). This is a **confounding factor** — security
guards are more common in older apartment complexes and commercial buildings
in lower-income neighborhoods, not in premium residential towers. The variable
captures building type, not luxury status.

> **Key takeaway:**
> - ✓ Luxury amenities (pool, sauna, jacuzzi) do correlate with higher prices
>   — hypothesis partially confirmed.
> - ✓ Non-luxury amenities (elevator, parking, warehouse) show *equal or stronger*
>   price effects than luxury ones — the hypothesis that non-luxury amenities
>   would show *no* meaningful difference is **rejected**.
> - The strongest price predictor in this analysis is not a luxury feature —
>   it is **elevator** and **parking**, the bread-and-butter of urban apartment value.

---

## Summary Table

| # | Hypothesis | Result | Effect Size | Practical Significance |
|---|-----------|--------|------------|----------------------|
| 1 | Metropolis homes smaller than small-city | ✅ Supported | r = 0.247 (small-medium) | Moderate — driven partly by villa outliers |
| 2 | Older homes (pre-1396) larger than new | ❌ Not supported | r = 0.154, d ≈ 0 | Negligible — belief not confirmed in listed data |
| 3 | Business deed → higher commercial price | ✅ Supported | r = 0.067 (negligible) | Weak — +15.6% but deed alone is minor factor |
| 4a | Luxury amenities → higher price | ✅ Mostly supported | r = 0.15–0.21 | Moderate, small samples |
| 4b | Non-luxury amenities → significant price diff | ✅ Strongly supported | r = 0.21–0.38 | Strong — elevator/parking dominate |
