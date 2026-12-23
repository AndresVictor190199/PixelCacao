# PixelCacao literature review

Start with [the four-page report](gap_review.pdf) or its [editable Markdown source](gap_review.md). This directory is separate from the manuscript build.

## Files

- The two query files contain proposed searches for Scopus and Web of Science Core Collection. No records were obtained directly from either service. The two extra searches J and K broaden terminology. Check whether the search union retrieves the six known papers listed at the end. Record missing papers separately from unindexed papers.
- The proposed introduction and optional discussion wording are in proposed_introduction.tex. The 11 new bibliographic records in additional_references.bib supplement the existing references. Only four new citations are used in the proposed paragraph. Other records support the review. Mashava et al. is a preprint.
- open_search_log.csv records the exact API expressions, counts and completion status for each date window. open_hits.csv preserves query membership. open_records.csv deduplicates by DOI and normalized titles when a DOI is missing. The text_flag column prioritizes potentially relevant records and does not decide inclusion. Neither hits nor flags count studies that demonstrate a gap.
- citing_records.csv lists forward citations of three seed papers and the filters used. Repeated identifiers indicate overlap across seeds. Citation coverage varies by index and date. Additional direct readings are linked in the report.

## Reproducing the open searches

The original keyword searches ran on 11 December 2026. The forward citation check ran on 13 December with the same publication cutoff. Use Python 3.11 or later with requests. Run these commands from a copy of this directory to keep the archived CSV results intact. The cache directory holds downloaded metadata and abstracts. Use a new cache path for a fresh search.

~~~powershell
python search_open.py ../literature_cache
python screen.py ../literature_cache
python forward_citations.py ../literature_cache
~~~

Data providers can revise metadata after the cutoff. If an API requires authentication for a larger result set, inspect the logged search before using any partial results. Abstract text is excluded from the distributed files.

## Finishing the two subscription searches

Save each database's export separately, including search date, exact query, collection, IDs, DOIs and abstracts. For each plausible match check whether the study uses a continuous symptom fraction, explicit changes in colour, fixed leaf pixels and classifiers, gains estimated from repeated scenes and changes expressed in percentage points. A paper can be a close precedent without satisfying every condition. Group journal articles with earlier versions before counting studies.

## Update of 21 December 2026

- The 24 archived searches were repeated with the publication cutoff moved to 21 December. They returned 425 hits instead of 421 and five records absent from the archive: manuscript classification (10.5281/zenodo.25137961), a crop residue dataset (10.1002/agj2.70657), hyperspectral segmentation (10.1016/j.optlastec.2026.117506), under-canopy navigation (no DOI) and an editorial on ornamentals (10.3389/fpls.2022.918864). By title none concerns severity under colour changes. The archived CSV files keep the results of 11 December.
- Shortened versions of queries J and K were run in OpenAlex (title and abstract). J returned 62 records, of which the 30 ranked first were screened by title and abstract excerpt. K returned 7, all screened. One additional SciSpace question returned 20 papers. None combined scene-derived shifts, fixed leaf pixels and changes in percentage points.
- Of the 32 earlier references of the manuscript, 31 were matched in OpenAlex by DOI or title, and so was Omarov et al. 2026. The IEC 61966-2-1 standard was not checked. This confirms that the records exist. It does not replace reading them. Zenkl et al. 2026 still has no volume or article number in Crossref.
- Figure 15 of Omarov et al. was checked in the open full text (PMC13782255). It evaluates synthetic corruption, occlusion and illumination variants from the same image collection, summarised by Dice score.
- Scopus and Web of Science remain to be searched.
