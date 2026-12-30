# Learning Notes — Luxury Clienteling Assistant

## Phase 1: Data Cleaning, Cancellation Rules, and Pareto Concentration

In real-world retail datasets, raw transaction logs are messy—they contain duplicate exports, anonymous checkouts, cancelled orders, postage fees, and zero-price error lines. If you skip cleaning, a single bad row (like a manual adjustment or a missing Customer ID) distorts every downstream segment and priority score.

For **cancellations** (invoices starting with `"C"` or negative quantities), we chose a simple, transparent rule: exclude them from positive purchase totals and log their exact count (`18,390` rows, `1.72%` of raw rows) and value (`-£1,084,812.98`) in the audit table. This keeps RFM metrics strictly positive and easy to explain to a store manager, while acknowledging the trade-off that a client who buys and returns frequently is slightly overstated compared to net spend.

The most important business takeaway from exploration is the **Pareto curve**: spending is heavily right-skewed (mean `£2,914.99` is more than 3× the median `£855.86`), and just the **top 10% of clients generate 63.90% of total revenue** (top 20% generate `77.18%`). In luxury clienteling, that concentration is why human advisors focus carefully on retaining and nurturing top clients rather than blasting mass promotions.

## Assumptions and limitations

- **Duplicate rows removed:** We dropped `34,335` exact duplicate rows (`3.22%` of raw rows) assuming they are export artifacts rather than identical repeat line items bought at the exact same timestamp.
- **Monetary is gross of returns:** Because `"C"` invoices and negative quantities are excluded from positive purchase totals, `monetary` reflects gross purchase value rather than net revenue after returns.
- **Wholesalers drive the Pareto curve:** UCI Online Retail II includes trade/wholesale buyers alongside retail shoppers (e.g., max total spend `£580,987.04` and max single-order value `£84,236.25`), which amplifies the concentration (`top 10% = 63.90%` of revenue).
- **No circular validation with `sim_client_tier`:** Because `sim_client_tier` is derived directly from total spend percentiles, it must **never** be used to validate or evaluate the KMeans segmentation (that would be data leakage / circular reasoning).

## Phase 2: RFM Feature Engineering and Why Retail Data is Skewed

**RFM** summarizes each client's relationship with three numbers measured against a fixed `snapshot_date` (`2011-12-10`, the day after the last transaction): **Recency** (days since last purchase—lower is better), **Frequency** (distinct invoices—higher is better), and **Monetary** (total spend). We also compute **average order value** and **tenure** (days between first and last purchase) to give advisors extra context.

Raw retail features are **heavily right-skewed**: most clients buy rarely and spend modestly (median `3` invoices and `£855.86`), while a tiny tail of wholesale/power buyers buys constantly and spends dramatically more (up to `373` invoices and `£580,987.04`, giving skewness `12.04` for Frequency and `25.34` for Monetary). If you feed raw numbers into a distance-based model like KMeans, those extreme outliers stretch the scale and pull cluster centers toward themselves. Applying `log1p()` compresses the long tail (`frequency` skew drops `12.04 → 1.00`, `monetary` skew drops `25.34 → 0.27`), putting small and large clients on a much fairer scale before clustering.

### Outlier check: Top 5 spenders & highest AOV client
- **Top 5 clients by monetary** (`18102`, `14646`, `14156`, `14911`, `17450`) all have **51 to 373 invoices**, **recency 1–10 days**, and **tenure 430–738 days** — classic **repeat wholesale/reseller accounts**, not one-off typos.
- **Highest average order value** (`16446`) has only **2 invoices**, **recency 1 day**, **tenure 205 days**, total spend `£168,472.50`, and AOV **`£84,236.25`** — a **single massive order** rather than repeat buying. We keep these clients in the data (so we don't hide real dataset characteristics), and flag them conceptually as a proxy-data limitation.

## Phase 3: KMeans Clustering, Scaling, Silhouette & Business Trade-offs

**Why we `log1p`-transform and scale before KMeans:** KMeans groups clients by Euclidean distance. Without `log1p()`, extreme spenders dominate the distance; without `StandardScaler`, `monetary` (in thousands of pounds) would completely overpower `frequency` (in tens of invoices). Transforming and standardizing puts Recency, Frequency, and Monetary on the same footing.

**What silhouette score measures & why `k` is also a business choice:** Silhouette score (from `-1` to `+1`) measures how tightly points sit inside their own cluster compared to the nearest neighboring cluster. Here, silhouette is highest at `k = 2` (`0.4380`) and has a local peak at `k = 4` (`0.3665`), with `k = 5` slightly lower (`0.3437`). Statistically, `k = 2` only splits clients into "active vs. inactive"—useless for a store advisor. We recommend **`k = 5`** because it cleanly separates five distinct advisor playbooks (*Top clients*, *At-risk high-value*, *Loyal regulars*, *New and promising*, and *Dormant*), while staying very stable across 5 random seeds (pairwise ARI: `min = 0.8993`, `mean = 0.9489`).

**Why dynamic rules instead of hard-coded cluster numbers:** KMeans assigns arbitrary integer IDs (`0..4`) that can swap whenever data changes. By converting centroids back to real units (`expm1(inverse_transform)`) and applying rules on standardized centroid scores, each segment always keeps the right luxury label.

**Honest interpretation of `k = 5`:** We chose `k = 5` for **business usefulness** (five distinct advisor playbooks), **not** because it has the highest silhouette score. Silhouette scores around **`0.34`** tell us the client base forms a continuous cloud rather than sharply separated "natural" islands—so KMeans is giving us a convenient, repeatable partition for actioning, not discovering hidden biological species. Notice also that **Dormant** (`1,606` clients) is mostly one-time buyers (`avg frequency = 1.25`, `median frequency = 1.0`, `avg tenure = 32.76 days`).

## Phase 4: Next Best Action Engine, Priority Formula & Brand Protection

In luxury clienteling, a model score alone is not enough—a store advisor needs to know **who to call first, what to say, and why**. Rather than using an opaque black-box recommender, we built a transparent, rule-based engine with strict business guardrails.

**Priority Score Formula (0 to 100):**
`priority_score = 0.45 * monetary_pct + 0.20 * frequency_pct + 0.20 * recency_risk + 0.15 * segment_base`
- `monetary_pct` (`0–100`): percentile rank of total client spend (weight **45%**).
- `frequency_pct` (`0–100`): percentile rank of distinct orders (weight **20%**).
- `recency_risk` (`0–100`): intervention urgency by days since last purchase (weight **20%**): `1–30d = 30`, `31–90d = 60`, `91–365d = 100` (prime lapsing window), `>365d = 25` (low win-back probability).
- `segment_base` (`0–100`): strategic priority per segment (weight **15%**): `Top clients = 100`, `Lapsing clients = 90`, `Loyal regulars = 70`, `New and promising = 65`, `Dormant = 15`.

**Guardrails:**
- **Contact fatigue (14-day Hold):** Any client contacted within the last 14 days (`days_since_contact <= 14`) gets a **Hold** flag, stays visible in the table, and does **not** consume an advisor's weekly call-list slot.
- **Weekly advisor capacity:** Each of the 5 fictional advisors gets at most **15** non-Hold clients per week, chosen strictly by priority score.
- **Luxury brand protection:** Zero discount or promotion terms exist anywhere in the action set—enforced automatically by `pytest`.

### Updated Phase 4 Assumptions (continuous `recency_risk`, reconnect rule, Lapsing reservation)
- **Continuous `recency_risk` (no step jumps):** For repeat buyers (`F >= 2`), risk scales linearly with `overdue_ratio = recency / typical_gap` (`20` at `<= 1.0x`, rising linearly to `100` at `>= 3.0x`; `typical_gap = max(1.0, tenure / (F - 1))`). For one-time buyers (`F == 1`), risk rises smoothly from `20` (0d) to `100` (365d), then declines gently to `40` at 730d.
- **Correlation / double-counting note:** `monetary_pct` and `frequency_pct` are correlated in retail data, and `segment_base` intentionally reinforces them so high-value clients stay prioritized—this is a deliberate business assumption rather than independent statistical factors.
- **Reconnect override:** For `Top clients` and `Loyal regulars` (`F >= 2`), if `recency > 90 days` or `overdue_ratio > 3.0`, the action flips from an invitation/thank-you to a **personal reconnect call** ("no invitation until we have spoken").
- **Lapsing slot reservation (business assumption):** Across 40 simulated advisors (`N = 15` slots/week each = `600` total slots), if `Lapsing clients` receive under `20%` of an advisor's call-list slots, we reserve `25%` (`ceil(0.25 * 15) = 4` slots) for that advisor's highest-priority eligible Lapsing clients.
- **Category discovery threshold:** A category counts as "bought" only if it accounts for `>= 5%` of the client's spend; fallback action is `"Welcome follow-up and deepen their preferred category"`.

### Rhythm Threshold & Co-Purchase Update
- **Rhythm threshold (`min_orders_for_rhythm = 4`):** Measuring a "typical order gap" from just 2 or 3 orders is noisy, so `overdue_ratio` is used **only when `frequency >= 4`**. Clients with `1–3` orders use the continuous absolute-recency curve instead.
- **Hold dates are simulated:** `sim_last_contact_date` is generated randomly (seed `42`) solely to demonstrate the 14-day Hold logic—it is not real outreach history.
- **Continuum reminder (`k = 4` vs. `k = 5`):** Merging `k = 5` down to `k = 4` collapses *New and promising* into *Loyal regulars* (`1,043` clients) and folds `725` *Loyal regulars* into *Top clients*, confirming that the segments sit on a continuum.

## Phase 5: Advisor-Facing Streamlit App

A good analytics tool is designed around the **end user's weekly decision**, not around dumping raw model diagnostics. Our Streamlit app separates the workflow into three focused views: **This week's call list** (15 ranked non-Hold clients plus a visible Hold table and CSV export), **Client detail** (RFM metrics, monthly spend timeline, category spend shares, and plain-English reason), and **Segments** (portfolio table, revenue-vs-client chart, and advisor slot allocation). Using `st.cache_data` ensures the app reads precomputed processed files instantly without re-running clustering on every click.

## Phase 6: FastAPI Service & Containerisation

Data science work only creates business value when other systems (like a store CRM or advisor tablet) can consume it reliably. Wrapping our precomputed segments and Next Best Actions in a **FastAPI** service exposes clean JSON endpoints (`/health`, `/clients/{client_id}`, `/segments`) with automatic OpenAPI documentation and `404` handling for unknown clients. Packaging the API in a **Dockerfile** ensures the service runs identically on any laptop or cloud server without "works on my machine" dependency issues.
