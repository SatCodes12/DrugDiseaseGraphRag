# Business Requirements: target pathway check

The owner wants every answer to show whether the graph holds a mechanistic path Drug -> target gene -> Disease, and a separate tool that runs the same check for any list of diseases. A path shows that a target of the drug is linked to the disease; it does not show the drug treats it, so it is displayed, not used for ranking.

Success: the top-10 table has a "Target pathway" column with the best path or None; a standalone read-only CLI reports paths for all or chosen diseases of a drug. No LLM call.
