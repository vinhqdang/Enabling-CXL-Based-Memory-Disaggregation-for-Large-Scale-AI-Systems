# IEEE Access resubmission package (Access-2026-59576)

| File | Upload as |
|---|---|
| `response_to_reviewers.pdf` | Author's Response Files |
| `manuscript_highlighted.pdf` | Highlighted PDF (new and changed words in yellow) |
| `manuscript.pdf` and `manuscript_source.zip` | Main Manuscript (PDF and LaTeX source) |
| `cover_letter.pdf` | Cover letter |
| `title_abstract_keywords.txt` | Text for the submission form |

Build:

    python3 paper/analysis/llm.py && python3 paper/analysis/second_gpu.py && python3 paper/analysis/robust.py
    python3 paper/make_ieee.py OUT
    paper/response/build.sh OUT/build submission_ieee_r1
    python paper/make_highlight.py submission_ieee/manuscript.pdf submission_ieee_r1/manuscript.pdf submission_ieee_r1/manuscript_highlighted.pdf

IEEE Access allows one resubmission. The submitted version of November 2026 is in `submission_ieee/`.
