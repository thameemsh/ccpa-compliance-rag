# Data Sources

Retrieval corpus for the CCPA RAG assistant. **Only the two documents in section 1 are indexed.** Downloaded 2026-11-30 from the California Privacy Protection Agency (CPPA).

## 1. Corpus (indexed for retrieval)

| Local file | Document | Source URL | Pages | Sections | SHA-256 |
|---|---|---|---|---|---|
| `ccpa_statute_2026.pdf` | California Consumer Privacy Act of 2018 (Cal. Civ. Code §1798.100 to 1798.199.100), effective 01/01/2026, includes the AB 137 and AB 566 updates, posted Dec 2025 | https://cppa.ca.gov/pdf/20260101_ccpa_statute.pdf | 66 | 46 | `d1bb2a12e84d754c87a94d11984d2dbc5613bc47766d0a23bdc4e3a70b876ae1` |
| `ccpa_regulations_2026.pdf` | CCPA Regulations (Cal. Code Regs. tit. 11, div. 6, ch. 1, §7000 to 7304), effective 1/1/2026 | https://cppa.ca.gov/regulations/pdf/ccpa_statute_eff_20260101.pdf | 103 | 61 | `8d57eba97a7fe13346b7827d0131e1ab84dc110c6ff20daa6fa6ec4a4329d0fe` |

### Notes
- **The regulations URL is misleading.** The CPPA's filename contains "statute", but the file is the **regulations** (Title 11, Division 6, Chapter 1). We checked it against the first page and the table of contents. We renamed it locally to avoid confusion.
- **The regulations cover 13 articles**, including the new 2026 ones: Article 9 Cybersecurity Audits, Article 10 Risk Assessments, Article 11 Automated Decisionmaking Technology (ADMT), and Article 12 Insurance Companies.
- **The statute link in our P.2 submission has moved.** The URL above is the current one, as noted in P.3.
- **To check that your copy matches ours**, run `shasum -a 256 data/raw/*.pdf` and compare the output with the SHA-256 column. If the CPPA updates the files, a fresh download will give different hashes; record any new version here as a new row instead of replacing the old one.

## 2. Background reading for the team (not searched by the assistant)

These two websites are **for us, not for the assistant**. We never add them to the search index, so the assistant can't find them, quote them or cite them. Its answers come only from the two PDFs above.

We use them to:
- **Find what's new in 2026.** The CPPA updates page summarises the new rules, which tells us which sections to write questions about.
- **Write realistic test questions.** The DOJ page explains the CCPA in plain English, which helps us phrase questions the way an ordinary person would ask them.

Why we keep them out of the index:
- **They're summaries, not the law.** Answers have to cite the actual statute or regulation.
- **It keeps the test fair.** If the pages we used to write the questions were also searchable, the assistant could find text worded almost exactly like the questions, and its results would look better than they really are.

| Source | URL |
|---|---|
| CPPA: CCPA Updates, Cybersecurity Audits, Risk Assessments, ADMT, and Insurance Regulations | https://cppa.ca.gov/regulations/ccpa_updates.html |
| California DOJ, Office of the Attorney General: CCPA overview and FAQs | https://oag.ca.gov/privacy/ccpa |
