# Postmortem Template — Offline RAG Assistant

> **Blameless by design.** A postmortem documents how *the system* allowed a
> failure, not who typed the line. Action items must be specific, owned, and
> dated — "be more careful" is not an action item.
>
> File completed postmortems as `docs/postmortems/YYYY-MM-DD-<slug>.md`.

---

## Metadata

| Field | Value |
|---|---|
| **Title** | *(one line: what broke, e.g. "Re-chunking silently invalidated qrels → all M3 nDCG numbers unreproducible")* |
| **Severity** | P1 / P2 / P3 |
| **Status** | Draft · In review · Action items tracked · Closed |
| **Date (incident)** | YYYY-MM-DD |
| **Date (report written)** | YYYY-MM-DD |
| **Author** | *(name / handle)* |
| **Reviewers** | *(names)* |
| **Milestone affected** | M0 / M1 / M2 / M3 / M4 / M5 / post-launch |
| **Related gate** | *(e.g. "M3 nDCG≥+0.05", "citation validator", "allowlist 3/3")* |
| **Related runbook entry** | *(e.g. D1, G2, A2 — link to RUNBOOK.md row)* |

---

## 1. Summary

*(3–5 sentences a newcomer can read in 30 seconds: what broke, who/what was
impacted, how long it was broken, root cause in one clause, current status.)*

---

## 2. Impact

| Dimension | Measurement |
|---|---|
| **User/demo impact** | *(e.g. "capstone demo aborted at step 3")* |
| **Duration** | *(detection → resolution, with timestamps)* |
| **Metrics affected** | *(e.g. "Recall@10 0.81 → 0.62; headline numbers invalid")* |
| **Frozen artifacts violated** | `corpus_manifest` □ · `chunk_v1` □ · `qrels`/`refusal_set` □ · none □ |
| **Data loss** | *(none / partial — be precise)* |
| **Recovery cost** | *(person-hours, re-runs)* |

---

## 3. Timeline

> Use **local time**. Include the detection point explicitly — if nobody
> noticed until a demo, that is a finding.

| Time | Event |
|---|---|
| HH:MM | *(first anomaly or trigger action)* |
| HH:MM | *(detection: how it surfaced — gate, test, log line, human)* |
| HH:MM | *(first response / mitigation started)* |
| HH:MM | *(root cause identified)* |
| HH:MM | *(service/metric restored, gate green again)* |

---

## 4. Root cause

**Primary cause:**

*(The direct technical mechanism — e.g. "chunker was edited in-place instead
of bumping chunk_v1 → chunk_id set changed → every downstream vector and qrel
silently pointed at stale content.")*

**Contributing factors:**

1. *(e.g. no test asserted chunk_id-set stability across re-ingest)*
2. *(e.g. eval reporter did not fail on manifest hash mismatch)*
3. *(e.g. review checklist lacks a "data freeze" line)*

**Five whys (optional but encouraged):**

1. Why did X happen? →
2. Why was that allowed? →
3. Why did the guardrail not catch it? →
4. Why was the guardrail missing? →
5. Why did we believe it was covered? →

---

## 5. Detection

| Question | Answer |
|---|---|
| How *should* it have been detected? | *(which gate/check/test)* |
| How *was* it detected? | *(actual path)* |
| Detection gap? | *(yes/no + what to add)* |
| Time-to-detect (ideal → actual) | |

---

## 6. Resolution & recovery

**Mitigation (stop the bleeding):**

*(exact commands/steps used — e.g. `git checkout data/qrels_retrieval.json && make eval`)*

**Permanent fix:**

*(code/config/test change, with PR link)*

**Verification:**

- [ ] `make test` green offline
- [ ] `make eval` headline numbers reproduce (hashes stamped in `eval/report.md`)
- [ ] Relevant hard gate re-verified: citation validator □ · allowlist □ · refusal 5/5 □ · idempotent re-ingest □
- [ ] `HF_HUB_OFFLINE=1 python scripts/check_offline.py` green

---

## 7. Action items

> Every row needs an **owner** and a **due date**. Items without both are
> follow-ups, not commitments.

| # | Action | Type (prevent/detect/respond) | Owner | Due | Status | PR/link |
|---|---|---|---|---|---|---|
| 1 | *(e.g. add `test_idempotent_reingest` asserting identical chunk_id **set**)* | prevent | | | open | |
| 2 | *(e.g. make eval reporter hard-fail on manifest hash mismatch)* | detect | | | open | |
| 3 | *(e.g. add freeze check to pre-demo checklist in RUNBOOK)* | respond | | | open | |

---

## 8. Lessons learned

**What went well:**

- *(e.g. frozen hashes made the invalidation diagnosable in minutes)*

**What went poorly:**

- *(e.g. gate ran after the demo, not before)*

**What we will do differently:**

- *(concrete process/code change — feed back into RUNBOOK.md / plan)*

---

## 9. Appendix

- **Logs / traces:** *(paths or paste)*
- **Eval diff:** before/after JSON or `eval/report.md` excerpts
- **Diagrams:** *(optional — link or inline mermaid of the failure path)*
- **Related incidents:** *(links to other postmortems)*
- **Reference plan section:** `capstone_plans/offline_rag_assistant.md` → *(milestone / pitfall row)*

---

### Quick checklist before submitting

- [ ] Summary readable in 30 seconds
- [ ] Timeline has a detection entry
- [ ] Root cause names a *system* condition, not a person
- [ ] Frozen-artifact violation box checked or explicitly "none"
- [ ] Every action item has owner + due date
- [ ] Verification steps actually run (paste outputs)
- [ ] Runbook row updated if a new troubleshooting entry is needed
