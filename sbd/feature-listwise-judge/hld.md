# High-Level Design

```
drug -> funnel (unchanged) -> build_packet per candidate (unchanged)
     -> ONE prompt: packets concatenated under "=== CANDIDATE id=... ===" headers
     -> listwise judge (one structured call) -> items[disease_id, rank, Judgment]
     -> per-candidate check_judgment against its own packet (unchanged)
     -> select(ranks=...): eligible = supported|weak; order by model rank; known cap; <= 10
     -> to_association (unchanged) -> prediction + audit
```

Design choices
- **Why revisit pointwise.** The pointwise HLD chose isolation so a strong neighbour cannot inflate a candidate. The cost showed on aspirin: no cross-candidate ranking, verdict-first ordering demoting a well-supported candidate, fillers that cannot be compared. Listwise trades some isolation (position and neighbour bias) for comparison, and for one call instead of thirty.
- **Mitigations for the bias.** Candidates are shown in the funnel's order; the prompt asks for a verdict per candidate from its own evidence before ranking; the citation check runs on each item against its own packet; verdict and rank are separate fields, so a disagreement between them is visible in the output JSON.
- **Code keeps the facts.** Known status, cap, dedupe, PMIDs, quotes and edge ids are code. The model contributes verdict, rationale, citations and rank.
- **Same packet text.** `build_packet` is reused unchanged, so pointwise and listwise are comparable on the same evidence.
- **Additive.** New `judge_listwise` and a `ranks` argument to `select`; defaults leave the pointwise path unchanged.
- **Not a model-callable tool yet.** For one drug name the funnel is run in code and its text passed to the model. A tool only matters once the agent can drill down (phase F).

Context size: 30 candidates with signals, quotes and chunks of `judge_chunk_chars` is estimated at 20k-40k tokens, which fits gpt-4.1. The audit records prompt characters so this can be checked.
