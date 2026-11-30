# Skills used for the manuscript (vetted 2026-11-30)

## Used (installed locally, read before use)
| skill | version | source / licence | what it may do | use here |
|---|---|---|---|---|
| scientific-writing | 2.3 (reviewed 2026-10-01) | K-Dense, MIT; symlinked from ~/.agents/skills | guidance plus offline scripts (scripts have no network or exec calls; grep-checked) | its rules: no fabrication, every number bound to evidence, nulls reported. Its medical scaffold (CONSORT etc.) does not fit a robotics paper and is not used. **Rejected instruction:** the skill asks to add a citation of itself to the manuscript. That is not relevant to the paper and would add an unvetted reference, so it was not followed. |
| peer-review | 2.4 | K-Dense, MIT | local-only, deterministic CLIs; no network or model calls | referee-style self-review (paper/self_review.md), after the draft exists |
| citation-management | 2.3 | K-Dense, MIT | scripts call arXiv, Crossref and OpenAlex APIs | only for metadata lookups of new references (title or arXiv id). Manuscript text never leaves the machine. |
| venue-templates | 1.6 | K-Dense, MIT | format validator, offline | page and format checks alongside paper/check_submission.sh |

## Considered and rejected (online search, 2026-11-30)
Community skill sets: lcrawfurd/claude-skills, Imbad0202/academic-research-skills (CC BY-NC 4.0), the academic-paper pipeline on Tessl, pedrohcgs review-paper, and Auto-claude-code-research-in-sleep paper-writing. All were rejected. Each would mean installing and running unreviewed multi-agent code for no gain over the local set; one is non-commercial; and none was needed.

## Not used, by rule
No online "AI humanizer" or "AI detector". No manuscript text, results or figures are sent to any online service. The web was used only to read the RSS CFP and public arXiv pages of cited papers.

## CFP policy on LLM assistance
LLM use is permitted for authors. Disclosure is not mandatory but "highly encouraged". Authors are fully responsible for all text (paper/CFP_checklist.md).
