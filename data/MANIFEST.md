# Kenneth French US return panels

**VERIFIED 2026-12-30** against the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). All five source archives identify the October 2026 CRSP database. [scripts/french.py](../scripts/french.py) reconstructed the supplied CSVs byte for byte. Counts exclude headers and include the date column. Hashes cover uncompressed UTF-8 CSV bytes with LF line endings.

| Local CSV | Inclusive dates | Rows | Columns | Return units | SHA-256 |
|---|---|---:|---:|---|---|
| `ff49_daily_2000_2026.csv` | 2000-01-03 to 2026-10-30 | 6,748 | 50 | decimal | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| `ff6_factors_monthly.csv` | 1963-07 to 2026-10 | 760 | 10 | percent | `09aa18194c8b863cb5e75cec88626b129b52268920193c5b7850ab2f60e5a070` |
| `portfolios_49_industry_monthly.csv` | 1969-07 to 2026-10 | 688 | 50 | percent | `780c182a0a76c5092a7bae3c662d41ecbfd750ea41b73895d63fa7e1c2dd8e40` |

The library permits summary statistics and prohibits redistribution of the underlying data, including in software. Inputs stay local and outside the MIT license. Run `python3 scripts/french.py` from the checkout for personal research use under the source terms. It caches the archives in `target/`, checks all three hashes before writing missing files and stores daily data as `.csv.gz`. Live URLs roll forward. If historical revisions change a hash, use the original archives under the cache names below or supply the matching CSVs in this directory. Verification also accepts an uncompressed daily file.

| Archive cache name | Primary CSV archive | Extraction |
|---|---|---|
| `49_Industry_Portfolios_daily.zip` | [Daily industries](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip) | First value-weighted table, divide by 100, eight decimals |
| `49_Industry_Portfolios.zip` | [Monthly industries](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip) | First value-weighted table, six decimals |
| `F-F_Research_Data_Factors.zip` | [Three factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip) | Mkt-RF_3F and SMB_3F retained for provenance |
| `F-F_Research_Data_5_Factors_2x3.zip` | [Five factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip) | Mkt-RF_5F, SMB_5F, HML, RMW, CMA and RF |
| `F-F_Momentum_Factor.zip` | [Momentum](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip) | Mom joined by YYYYMM, all monthly factors at six decimals |

The study uses the five-factor definitions of market excess return and size plus HML, RMW, CMA and momentum. RF is subtracted from industry returns. Published monthly returns are used directly, independently of the rounded daily series.
