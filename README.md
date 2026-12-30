# Luxury Clienteling Assistant

An explainable, advisor-facing CRM and clienteling tool built on the public UCI **Online Retail II** proxy dataset with clearly labelled simulated (`sim_*`) client attributes.

---

## 1. Business Context

- **User:** A store advisor / client relations manager at a luxury maison.
- **Decision supported:** Which clients to contact this week, in what order, and with what action — a private preview, an event invitation, a personal follow-up call, a thank-you note, or a gentle re-engagement.
- **Cost of a wrong answer:**
  - Contacting the wrong client wastes limited advisor time.
  - Neglecting a top client who is lapsing can lose a disproportionate share of revenue.
  - Over-contacting a loyal client damages the relationship and brand exclusivity.

---

## 2. Why This Is Different from an E-commerce Recommender

This is deliberately **not** an Amazon-style automated recommendation feed:

- **Human advisor in the loop:** The tool ranks and explains; the advisor decides and makes the outreach.
- **Loyalty over reach:** It protects a small number of high-value relationships rather than maximising click-through or conversion volume.
- **Brand protection:** Top-tier clients are never offered discounts or promotions.
- **Contact fatigue:** Clients contacted in the last 14 days are flagged with a hold rather than recommended again.
- **Explainability:** Every recommendation includes a plain-English reason using the client's actual numbers.

---

## 3. Data & Simulated Enrichment

### Primary dataset (proxy)
- **Source:** UCI Machine Learning Repository — *Online Retail II* (transactions from a UK-based online gift retailer, Dec 2009 to Dec 2011).
- **Honest disclaimer:** This is **not** luxury data. It is a public proxy dataset used to demonstrate RFM, clustering, and rule-based clienteling mechanics. No results here are claimed to be real luxury outcomes.

### Simulated enrichment layer (`sim_*`)
Because the public dataset has no luxury CRM attributes, a small, clearly labelled simulated layer was generated with a fixed random seed (`42`):

| Field | How it is generated |
|---|---|
| `sim_client_tier` | Derived deterministically from total client spend (not random). |
| `sim_advisor_id` | Randomly assigned from 5 fictional advisors (`seed=42`). |
| `sim_last_contact_date` | Random plausible last-contact date (`seed=42`), used strictly to demonstrate the 14-day contact-fatigue hold logic. |
| `sim_preferred_category` | Derived from keyword mapping on product `Description`, with a documented fallback when no keyword matches. |

Every simulated column is prefixed with `sim_` and surfaced with a visible "Simulated data" notice in the Streamlit app.

---

## 4. Approach

### 4.1 Cleaning rules
- Combined transaction sheets into a single table and derived `Revenue = Quantity × Price`.
- Removed rows with missing `Customer ID` (recorded removed count and revenue share in `data/processed/cleaning_audit.csv`).
- Handled cancellations (`Invoice` starting with `"C"`) and excluded non-product rows (postage, manual adjustments, bank charges), non-positive prices, and obvious errors.
- Full step-by-step audit saved to `data/processed/cleaning_audit.csv`.

### 4.2 RFM features
- Snapshot date set to the day after the last transaction.
- Per client computed:
  - **Recency:** days since last purchase.
  - **Frequency:** number of distinct invoices.
  - **Monetary:** total revenue.
  - **Average order value (AOV)** and **tenure** (days between first and last purchase).
- Because R, F, and M are right-skewed, they are transformed with `log1p` and standardised before clustering.

### 4.3 Segmentation (KMeans)
- Ran KMeans for `k = 2..8` with elbow and silhouette analysis.
- Compared `k = 4` (silhouette `0.3665`) vs `k = 5` (silhouette `0.3437`); chose **`k = 5`** for business usefulness and advisor playbooks.
- Cluster labels are assigned by ranking centroids on R, F, M — not hard-coded cluster IDs:
  - Top clients
  - At-risk high-value
  - Loyal regulars
  - New and promising
  - Dormant
- Sanity check: compared KMeans segments against a 1–5 quantile RFM score.
- Outputs: `clients_rfm.csv`, `clients_segmented.csv`, `segment_summary.csv`.

### 4.4 Next-best-action rules & priority score
Rule-based and explainable (implemented in `src/actions.py`):
- **Top clients:** private preview / event invitation.
- **At-risk high-value:** personal follow-up call from the advisor within a week.
- **Loyal regulars:** thank-you note and early access to new arrivals.
- **New and promising:** welcome follow-up and cross-category introduction using co-purchase rates (`P(spend ≥ 5% in candidate | spend ≥ 5% in top mapped category)`).
- **Dormant:** low-priority gentle re-engagement or no contact.
- **Contact fatigue:** if `sim_last_contact_date` is within 14 days, the client is placed on hold/flagged rather than actively recommended.
- **Brand protection:** top-tier clients never receive discount or promotion actions.
- **Priority score (0–100):** combines segment weighting, recency, monetary value, and hold status so the weekly call list can be ranked for advisor capacity.

---

## 5. Results

All numbers below come from computed outputs in `data/processed/`.

### Cleaning summary
[PASTE the small table from `cleaning_audit.csv` here]

### Segment summary
[PASTE the segment table from `segment_summary.csv` here: segment name, client count, share of clients, share of revenue, average R/F/M]

### Key findings
- **Top spenders are likely resellers/wholesale outliers:** clients `18102`, `14646`, `14156`, `14911`, and `17450` show wholesale patterns (51–373 orders across 430–738 days), and `16446` has a single huge order pattern (AOV £84,236.25 across 2 orders). They are kept in the dataset so the analysis reflects the raw source honestly.
- **Segments sit on a continuum:** silhouette is `0.3665` at `k = 4` and `0.3437` at `k = 5`, indicating clients form a continuous cloud rather than sharply separated clusters.
- **Co-purchase introductions are a proxy:** raw co-purchase rates for mapped categories are high because many clients clear the 5% threshold in most categories; a lift-based metric (`co-purchase rate / baseline category rate`) would be the next refinement.
- **Pareto concentration:** [PASTE top 10% / top 20% revenue share from your Phase 1 EDA output here]

### App screenshots
Place screenshots from the Streamlit app in `docs/assets/` and reference them here, for example:
- `docs/assets/streamlit_call_list.png` — This week's call list
- `docs/assets/streamlit_client_detail.png` — Client detail view
- `docs/assets/streamlit_segments.png` — Segment overview

---

## 6. Limitations & What I Would Do with Real Luxury Data

- **Proxy dataset mismatch:** Online Retail II is a UK online gift retailer, not a luxury maison; top spenders include wholesale/reseller outliers.
- **Simulated CRM attributes:** advisor assignment, last contact date, and tier attributes are simulated.
- **With real luxury data, I would:**
  - Use full CRM and clienteling history (boutique visits, advisor notes, client preferences, consent and contact rules).
  - Model product categories and collections natively rather than keyword-mapping descriptions.
  - Evaluate actions with holdout outreach experiments rather than static rules.
  - Add customer lifetime value (BG/NBD + Gamma-Gamma) on a calibration/holdout split.

---

## 7. How to Run

### Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
