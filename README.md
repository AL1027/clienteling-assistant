# Luxury Clienteling Assistant

An explainable, advisor-facing CRM and clienteling tool built on the public UCI **Online Retail II** proxy dataset with clearly labelled simulated (`sim_*`) client attributes.

## Notes & Proxy-Data Limitations (Summary)
- **Top 5 clients by spend are likely resellers:** Clients `18102`, `14646`, `14156`, `14911`, and `17450` show wholesale/reseller patterns (51–373 orders across 430–738 days), and `16446` has a single huge order (AOV £84,236.25 across 2 orders). They are **kept in the dataset** so the analysis reflects the raw source honestly.
- **Hold dates are simulated:** `sim_last_contact_date` is randomly generated (seed `42`) strictly to demonstrate the 14-day contact-fatigue Hold logic.
- **Segments sit on a continuum:** Comparing `k = 4` vs. `k = 5` (silhouette `0.3665` vs. `0.3437`) shows the client base forms a continuous cloud rather than sharply separated clusters; `k = 5` was chosen for five distinct advisor playbooks.
- **Co-purchase introductions are a proxy:** Category recommendations for *New and promising* clients use `P(spend >= 5% in candidate | spend >= 5% in top mapped category)` computed from keyword-mapped descriptions. Because many clients clear the 5% threshold in most categories, these raw co-purchase rates are naturally high—this acts as a popularity-style proxy, and **lift** (co-purchase rate divided by baseline category rate) would be a better next step. Real luxury houses would combine full purchase history with advisor knowledge and client preferences.

*(Full 9-section README will be completed at the end of the project once the app, API, and tests are finalized.)*
