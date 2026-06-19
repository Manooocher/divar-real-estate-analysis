# Divar Real Estate Analysis
### End-to-End Data Science on 1,000,000 Iranian Property Listings

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle)](https://www.kaggle.com/datasets/valakhorasani/divar-real-estate-dataset1m-persian-property-ads)

A full data science pipeline applied to one million real estate listings scraped from [Divar](https://divar.ir) — Iran's largest property marketplace. The project covers everything from raw data cleaning and Persian text handling to statistical hypothesis testing, geographic clustering, and a production-grade price prediction model.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [Pipeline Summary](#pipeline-summary)
- [Key Findings](#key-findings)
- [Hypothesis Testing Results](#hypothesis-testing-results)
- [Clustering](#clustering)
- [Price Prediction Model](#price-prediction-model)
- [Installation](#installation)
- [Usage](#usage)
- [Technical Notes](#technical-notes)

---

## Project Overview

This project was built as a comprehensive exercise across the full data science stack. Starting from a raw 60-column, 1M-row CSV — with Persian numerals, Jalali calendar dates, mixed-type columns, and up to 97% null rates in some fields — the goal was to produce defensible statistical insights and a machine learning model that predicts residential sale prices without data leakage.

**What makes this project non-trivial:**

- **Scale:** 1,000,000 listings, 534 MB raw, across 240+ Iranian cities
- **Language complexity:** Persian/Arabic numerals, Jalali (Solar Hijri) calendar parsing, right-to-left text in visualizations
- **Data quality:** 60 raw columns reduced to 38 clean features after systematic null strategy and leakage detection
- **Honest modeling:** an initial R²=0.986 was identified as data leakage (`price_per_sqm` derived from the target) and corrected to a genuine R²=0.844

---

## Dataset

| Property | Value |
|----------|-------|
| Source | [Kaggle — Divar Real Estate Dataset 1M](https://www.kaggle.com/datasets/valakhorasani/divar-real-estate-dataset1m-persian-property-ads) |
| Raw size | 1,000,000 rows × 60 columns |
| Memory (raw) | 534 MB |
| Date range | 1401–1403 (Jalali) / 2022–2024 |
| Transaction types | Sale (566,444) · Rent (291,969) · Other (141,587) |
| Geographic coverage | 240+ Iranian cities |

The dataset is **not included** in this repository. Download it from Kaggle and place it at `data/real_estate_ads.csv`.

---

## Repository Structure

```
divar-real-estate-analysis/
├── notebooks/
│   └── note.ipynb               # full pipeline — 67 cells, end-to-end
├── figures/                     # all saved plots (PNG)
│   ├── plot1_categories.png
│   ├── plot2_construction_year.png
│   ├── plot3_monthly_listings.png
│   ├── plot4_price_by_cat3.png
│   ├── plot6_rent_trend.png
│   ├── plot7_real_vs_nominal.png
│   ├── plot8_correlation.png
│   ├── plot9_amenities_by_city.png
│   ├── h1_boxplot.png
│   ├── h2_histogram.png
│   ├── h3_deed_price.png
│   ├── h4_forest_plot.png
│   ├── cluster_part3_kdist.png
│   └── model_final_report.png
├── reports/
│   ├── hypothesis_testing_report.md
│   └── notebook_code_review.md
├── README.md
└── requirements.txt
```

---

## Pipeline Summary

### 1 · Data Loading & Audit

Raw data loaded with `low_memory=False` to handle mixed-type columns. Initial audit revealed three critical issues: Persian/Arabic numeral strings (`۱۲۳` instead of `123`), Jalali dates stored as Gregorian strings, and amenity columns using `True`/`False`/`NaN` patterns where `NaN` semantically meant "does not have" — not "missing".

### 2 · Preprocessing

| Step | Detail |
|------|--------|
| **Null strategy** | Drop columns with >35% null (protected: price targets, coordinates). Drop rows without geographic coordinates. |
| **Persian numerals** | Custom `str.translate()` mapping for `۰–۹` and `٠–٩` |
| **Jalali calendar** | `jdatetime` library — extract year/month in Solar Hijri; month names mapped to ordered Persian labels |
| **Amenity encoding** | `(series.astype(str).str.lower() == 'true').astype(int)` — correctly handles `True`/`False`/`'unselect'`/`NaN` |
| **Outlier capping** | `p99` clip on price, rent, credit, building size — preserves rows, removes placeholder values (e.g. 999,999,999,999,999) |
| **Geo-fence** | lat ∈ [25, 40], lon ∈ [44, 64] — removes listings outside Iran |
| **City tier** | Rule-based mapping: 9 metropolises · 50+ mid-cities · remainder small city |

**Final clean dataset:** 655,608 rows × 38 columns · 234 MB

### 3 · Feature Engineering

| Feature | Formula | Purpose |
|---------|---------|---------|
| `transaction_type` | `sale` / `rent` / `other` from price/rent pattern | Model stratification |
| `building_age` | `1403 − construction_year_clean` | Non-linear age effect |
| `price_per_sqm` | `price_value / building_size` | EDA only — excluded from model |
| `luxury_score` | pool + sauna + jacuzzi + barbecue ∈ {0..4} | Amenity signal |
| `amenity_score` | elevator + parking + warehouse + balcony ∈ {0..4} | Base amenity signal |
| `is_pre96` | `construction_year_clean < 1396` | Hypothesis test flag |
| `city_tier` | metropolis / mid_city / small_city | Geographic proxy |
| `utm_x`, `utm_y` | EPSG:4326 → EPSG:32639 (Zone 39N) | Metric coordinate space for clustering |
| `city_median_ppsm` | Median price/m² per city (aggregate) | Safe location proxy — no per-listing leakage |
| `size_x_rooms` | `building_size × rooms_count_clean` | Interaction feature |

---

## Key Findings

### Exploratory Analysis

**Category distribution:** Residential listings dominate (apartment-sell and apartment-rent together account for the majority of cat3 supply). Commercial listings cluster heavily in Tehran, Mashhad, and Isfahan.

**Construction year:** Median build year is 1395; the distribution is left-skewed with a peak around 1395–1401, reflecting the surge in new construction over the past decade.

**Seasonal patterns:** Sale listings peak in Ordibehesht–Khordad (spring) and again in Shahrivar (late summer), consistent with the traditional Iranian real estate calendar. Rental listings follow a similar but flatter seasonal curve.

**Geographic density:** Heatmap confirms Tehran as the dominant listing concentration, followed by Mashhad and Karaj. Northern coastal cities (Nur, Chamestan, Nowshahr) show high density in the `temporary-rent` category due to vacation villa listings.

**Amenity distribution by city tier:**

| Amenity | Metropolis | Mid City | Small City |
|---------|-----------|---------|------------|
| Elevator | 48.5% | 32.9% | 17.4% |
| Balcony | 44.2% | 43.3% | 32.9% |
| Pool | 0.00% | 0.71% | 0.67% |
| Barbecue | 0.00% | 1.40% | 1.53% |

Pool and barbecue are near-zero in metropolises because the listing category there is dominated by urban apartments. These amenities concentrate in villa and vacation properties in smaller cities — a Simpson's Paradox: luxury amenities appear more common outside major cities because the property *type* composition differs.

**Real vs Nominal price trend (1402–1403):** Using CBI annual inflation rates (32.7% for 1402, 35.0% for 1403), median sale price grew nominally from 3.28B to 2.90B Toman — already a nominal decline in the available data window, with the real-terms decline steeper after deflation.

**Correlation matrix (Spearman):** `building_size` shows the strongest positive correlation with `price_value` (ρ ≈ 0.55). Latitude has a moderate negative correlation (northern cities command higher prices). `rooms_count_clean` correlates with `building_size` (ρ ≈ 0.62) as expected.

---

## Hypothesis Testing Results

All tests used **Mann-Whitney U** (non-parametric, confirmed non-normal distributions via Shapiro-Wilk). Groups were capped at 50,000 samples to avoid large-n significance inflation. Effect sizes reported alongside p-values.

> **Important:** With n > 600,000, virtually any difference reaches p < 0.05. Effect size (rank-biserial r) is the primary interpretive metric.

### H1 — Metropolis homes are smaller than small-city homes

| | Metropolis | Small City |
|-|-----------|------------|
| n (sampled) | 50,000 | 50,000 |
| Median size | 100 m² | 125 m² |
| Mean size | 184 m² | 449 m² |

```
Test : Mann-Whitney U (one-tailed, alternative='less')
p    : < 2.2e-308
r    : 0.247 (small-medium effect)
d    : -0.244
```

**✅ Hypothesis supported.** Metropolis residential properties are significantly smaller. The mean gap (184 vs 449 m²) is inflated by villa outliers in small-city listings; the median gap (100 vs 125 m²) is more representative. Effect size is small-to-medium — city density constrains apartment size, but the effect is not dramatic.

---

### H2 — "Old homes were bigger" (pre-1396 vs 1396+)

| | Pre-1396 | 1396+ |
|-|---------|-------|
| n (sampled) | 50,000 | 50,000 |
| Median size | 88 m² | 100 m² |
| Mean size | 143 m² | 147 m² |

```
Test  : Mann-Whitney U (one-tailed, alternative='greater')
       Levene's test confirmed unequal variance (p=0.045)
p     : 1.000 (no evidence for H₁)
r     : 0.154
d     : -0.008 (negligible)
```

**❌ Hypothesis not supported.** The data shows the opposite directional trend: newer homes have a higher median. Cohen's d ≈ 0 confirms the difference is practically negligible. Likely explanation: survivorship bias — older small urban apartments are still listed, while older large homes were demolished and replaced by apartment blocks.

---

### H3 — Business deed increases commercial sale price

| | With Deed | Without Deed |
|-|----------|-------------|
| n | 14,127 | 17,836 |
| Mean price | 10.0B Toman | 8.6B Toman |
| 95% CI | [9.69B, 10.26B] | [8.43B, 8.85B] |

```
Test        : Mann-Whitney U (two-sided)
p           : 5.38e-25
r           : 0.067 (negligible effect)
Price diff  : +15.6%
```

**✅ Statistically significant, but practically weak.** Properties with a business deed command a 15.6% price premium on average, and confidence intervals do not overlap. However, effect size r = 0.067 is negligible — deed status is a signal, not a primary price driver. Location and size dominate.

---

### H4 — Luxury vs non-luxury amenities and price (Bonferroni-corrected, α' = 0.05/9 ≈ 0.006)

| Amenity | Type | Effect r | Price diff | Significant |
|---------|------|---------|------------|-------------|
| Parking | Non-luxury | **0.382** | +34.4% | ✓ |
| Elevator | Non-luxury | **0.359** | +36.6% | ✓ |
| Warehouse | Non-luxury | **0.320** | +20.0% | ✓ |
| Jacuzzi | Luxury | 0.212 | +41.8% | ✓ |
| Balcony | Non-luxury | 0.210 | +7.6% | ✓ |
| Pool | Luxury | 0.153 | +19.9% | ✓ |
| Sauna | Luxury | 0.152 | +40.0% | ✓ |
| Security Guard | Non-luxury | 0.102 | −26.0% | ✓ |
| Barbecue | Luxury | 0.033 | −8.3% | ✗ |

**Key insight:** Non-luxury amenities (elevator, parking, warehouse) show *stronger* effect sizes than most luxury ones. These are standard features of mid-to-high quality urban buildings and function as strong quality signals. The security guard anomaly (negative correlation) reflects confounding: guards are common in older commercial complexes in lower-income districts, not premium towers.

---

## Clustering

### K-means (k=10, 5 features)

**Features:** `utm_x`, `utm_y`, `price_value`, `building_size`, `amenity_score`
— scaled with `StandardScaler`, coordinates converted to UTM Zone 39N (metric)

**k selection:**
- KneeLocator suggested **k=6** (Elbow method)
- Best Silhouette Score at k=2 (0.714), but k=10 chosen for domain alignment (9 major metros + general cluster)
- k=10 WCSS: 425,019

The resulting clusters align geographically with major Iranian urban centers, with the largest cluster (n=98,602) capturing the Tehran metropolitan sprawl and surrounding satellite cities.

### Optimal k analysis

| k | WCSS | Silhouette |
|---|------|------------|
| 2 | 83,117 | 0.714 |
| 6 | 32,773 | **0.407** |
| 10 | 22,909 | 0.398 |
| 20 | 13,103 | 0.355 |

### DBSCAN (2 features: UTM only)

**Goal:** 3 geographically meaningful clusters using density-based spatial partitioning.

Grid search over eps ∈ [0.05, 1.50] and min_samples ∈ [20, 500] on a 20k subsample identified multiple valid parameter combinations for exactly 3 clusters:

| eps | min_samples | Clusters | Noise |
|-----|------------|---------|-------|
| 0.45 | 50 | **3** | 0.4% |
| 0.50 | 100 | **3** | 0.9% |
| 0.60 | 200 | **3** | 1.3% |

**Final parameters:** `eps=0.45, min_samples=50` on 30,000 subsample.

**Hyperparameter effects:**
- `eps` (neighborhood radius): smaller → more fragmented clusters + higher noise; larger → clusters merge into one
- `min_samples` (core point threshold): smaller → easier cluster formation, less noise; larger → requires denser cores, more outliers labeled noise

**Why DBSCAN over K-means for geographic clustering:** DBSCAN finds clusters of arbitrary shape and explicitly labels sparse rural listings as noise, naturally separating Tehran's dense urban blob from secondary metros and scattered provincial listings — something K-means cannot do without pre-specifying that structure.

---

## Price Prediction Model

### Setup

| | Detail |
|--|--------|
| **Target** | `log1p(price_value)` — log transform to normalize right-skewed distribution |
| **Scope** | Residential-sell only (299,895 listings after filtering) |
| **Price filter** | ≥ 1B Toman (removes listings with data-entry errors and placeholder prices) |
| **Split** | Train 60% / Validation 20% / Test 20% (stratified on `city_tier`) |
| **Algorithm** | LightGBM (GBDT) |
| **Early stopping** | On validation set — test set never used during training |

### Features (37 total)

| Group | Features |
|-------|---------|
| **Numeric (11)** | building_size, rooms_count_clean, building_age, amenity_score, luxury_score, utm_x, utm_y, land_size, size_x_rooms, luxury_x_size, city_median_ppsm |
| **Cluster dummies (9)** | cluster_1 … cluster_9 (from K-means, drop_first=True) |
| **City tier (2)** | city_tier_mid_city, city_tier_small_city |
| **Month dummies (11)** | jalali_month_name_* |
| **Age bin dummies (4)** | age_bin_recent/medium/old/very_old |

### Results — Test Set

| Metric | Value |
|--------|-------|
| **R²** | **0.844** |
| **MAE** | 1.727 B Toman |
| **RMSE** | 4.519 B Toman |
| **Median APE** | **16.91%** ← primary metric |
| **Mean APE** | 29.31% |
| Test samples | 59,979 |

### Performance by price range

| Range | n | Median APE | Mean APE |
|-------|---|-----------|---------|
| 1B – 3B | 25,395 | 17.5% | 35.8% |
| 3B – 6B | 16,978 | **14.5%** | 20.5% |
| 6B – 15B | 12,097 | 17.6% | 24.0% |
| > 15B | 4,804 | 19.0% | 27.0% |

The model performs best in the 3B–6B range (the most populated price band) with Median APE = 14.5%.

### Top 15 features by gain

| Rank | Feature | Gain | Note |
|------|---------|------|------|
| 1 | `cluster_3` | 247,236 | Spatial premium zone (likely N. Tehran) |
| 2 | `city_median_ppsm` | 225,247 | City-level price/m² signal |
| 3 | `size_x_rooms` | 165,193 | Size × rooms interaction |
| 4 | `building_size` | 144,444 | Core physical attribute |
| 5 | `utm_y` | 70,458 | North-South price gradient |
| 6 | `utm_x` | 62,276 | East-West location |
| 7 | `land_size` | 30,256 | Villa/plot premium |
| 8 | `rooms_count_clean` | 28,167 | Room count |
| 9 | `amenity_score` | 22,681 | Building quality proxy |
| 10 | `building_age` | 13,845 | Age depreciation |

### Data leakage — what was caught and fixed

An initial model using `price_per_sqm` as a feature achieved R²=0.986. This was identified as **data leakage**: `price_per_sqm = price_value / building_size`, and since `building_size` is also a feature, the model could trivially recover `price_value = price_per_sqm × building_size`. Removing this feature dropped R² to its honest value of 0.844. The high-R² result is documented in the notebook as a cautionary example of why every feature must be audited against the target variable before training.

---

## Installation

```bash
git clone https://github.com/Manooocher/divar-real-estate-analysis.git
cd divar-real-estate-analysis
pip install -r requirements.txt
```

**requirements.txt**
```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
lightgbm>=4.0
folium>=0.14
jdatetime>=4.1
pyproj>=3.5
kneed>=0.8
statsmodels>=0.14
scipy>=1.11
```

---

## Usage

Download the dataset from Kaggle and place it at `data/real_estate_ads.csv`, then open and run `notebooks/note.ipynb` top to bottom. The notebook is structured to run sequentially — all preprocessing, feature engineering, analysis, and modeling cells are ordered and reproducible from a single `Restart Kernel & Run All`.

---

## Technical Notes

**Why Mann-Whitney U over t-test:** Shapiro-Wilk tests confirmed all price and size distributions are non-normal (p < 0.0001). Mann-Whitney U is used throughout hypothesis testing as it makes no normality assumption.

**Why Median APE over MAPE:** Mean APE is sensitive to listings with very low true prices (division by near-zero). Median APE is robust to these outliers and gives a more honest picture of typical prediction accuracy.

**Why UTM over lat/lon for clustering:** Latitude/longitude are angular units — Euclidean distance in degrees is not uniform across Iran's geography. Converting to UTM Zone 39N (metric) ensures that 1 unit of distance means the same thing everywhere in the feature space.

**Why residential-sell only for the model:** The dataset contains three structurally different transaction types (sale, rent, commercial) with different pricing mechanics. Training a single model on all types introduces unnecessary variance. A focused residential-sale model achieves better R² and more interpretable feature importances.

**Sampling in hypothesis testing:** With 655,608 rows, any real difference produces p < 0.05 regardless of practical significance. All hypothesis tests cap each group at 50,000 random samples (random_state=42) before testing, and report both p-value and effect size (rank-biserial r). Effect size is the primary interpretive metric.

---

## License

MIT License. Dataset subject to Kaggle terms of use.