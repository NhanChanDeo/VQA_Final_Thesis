# CrossVQA Partner Manual Visual Inspection Kit (test)

## Design Protocol (200 Failures = 100 DocVQA + 100 TextVQA, Double-Blinded Overlap n=20)
- **Partner 1 (`Tran Duy Tung - B22DCKH117`)**: Open `partner_1_tung_110.html` (110 items: first 55 DocVQA + first 55 TextVQA).
- **Partner 2 (`Hoang Duc Tai - B22DCKH105`)**: Open `partner_2_tai_110.html` (110 items: last 55 DocVQA + last 55 TextVQA).
- **Shared Overlap Set (`Cohen's kappa`)**: **20 items** (10 DocVQA + 10 TextVQA) appear in BOTH partners' workbooks with **Blind Mode ON by default** (rule hints hidden).

## 3-Step Partner Workflow (Works Offline in Any Browser)
1. Double-click your HTML file directly (`partner_1_tung_110.html` or `partner_2_tai_110.html`).
2. Press keys `1`–`7` to classify each visual card (`O` toggles OCR boxes, `B` toggles Blind Mode, `←`/`→` navigate).
3. Click **Export CSV** when done to download `error_taxonomy_partner_1_tung.csv` and `error_taxonomy_partner_2_tai.csv`, then merge & compute Cohen's kappa:
   ```bash
   python EVALUATION/ALT_THREE_SPLITS/summarize_error_taxonomy.py \
       --merge_partner_csvs path/to/error_taxonomy_partner_1_tung.csv path/to/error_taxonomy_partner_2_tai.csv \
       --base_csv EVALUATION/ALT_THREE_SPLITS/results/test/error_taxonomy_200_B4.csv \
       --merged_out EVALUATION/ALT_THREE_SPLITS/results/test/error_taxonomy_200_B4.csv
   ```
