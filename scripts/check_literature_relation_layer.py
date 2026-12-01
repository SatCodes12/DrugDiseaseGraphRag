"""Offline checks for the literature relation layer (sbd/feature-literature-relation-layer).

    uv run python -m scripts.check_literature_relation_layer

No network, model or database.
"""

from __future__ import annotations

import asyncio

from src.agents.funnel_agent import mmr_order
from src.agents.judge import Judgment, build_packet, check_judgment
from src.agents.selection import known_status
from src.data.pubtator import clean_highlight, entity_name
from src.retrieval.candidates import Candidate, Signals


def check(cond: bool, label: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + label)
    if not cond:
        raise SystemExit(1)


def main() -> None:
    hl = ("the mean duration of @<m>DISEASE_Headache</m> @DISEASE_MESH:D006261 @@@headache@@@ in the "
          "@<m>CHEMICAL_Aspirin</m> @CHEMICAL_MESH:D001241 @@@aspirin@@@-treated group was lower.")
    check(clean_highlight(hl) == "the mean duration of headache in the aspirin-treated group was lower.",
          "PubTator highlight markup is reduced to the surface text")
    check(entity_name("@DISEASE_Arthritis_Rheumatoid") == "Arthritis Rheumatoid", "entity ids map to display names")

    r = {"a": 1, "b": 2, "c": 3}
    v = {"a": [1.0, 0.0], "b": [0.99, 0.1], "c": [0.0, 1.0]}
    check(mmr_order(r, v, 0.7) == {"a": 1, "c": 2, "b": 3}, "MMR moves a near-duplicate behind a distinct answer")
    check(mmr_order(r, v, 1.0) == r and mmr_order(r, {}, 0.7) == r, "lambda 1.0 or no embeddings keeps the order")

    q = {"pmid": "123", "sentence": "Aspirin relieved pain in most patients.", "edge_id": "DRUG:X|TREATS|DISEASE:P|pubtator3"}
    sig = Signals(mined_treat=800, mined_cause=8, mined_edge_ids=[q["edge_id"]], mined_pmids=["123"], mined_quotes=[q])
    cand = Candidate(representative_id="DISEASE:P", label="pain", disease_ids=["DISEASE:P"], signals=sig)
    packet = build_packet("ASPIRIN", cand, known_status(cand, mask_known=False), {})
    check("TEXT-MINED LITERATURE" in packet.text and "800" in packet.text and q["edge_id"] in packet.shown_edge_ids,
          "the judge packet shows mined counts and the citable mined edge")
    check(known_status(cand, mask_known=False) == "literature_reported", "a mined-only candidate is literature_reported")
    j, drops = check_judgment(Judgment(verdict="supported", rationale="ok", cited_edge_ids=[q["edge_id"]],
                                       key_quote="Aspirin relieved pain in most patients."), packet)
    check(j.verdict == "supported" and j.key_quote and drops["dropped_quote"] == 0,
          "a mined edge citation and its sentence pass the citation check")
    check(packet.edge_pmids[q["edge_id"]] == ["123"], "PMIDs for a mined edge come from stored data")


if __name__ == "__main__":
    main()
    print("All checks passed.")
