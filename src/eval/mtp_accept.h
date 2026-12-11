// Acceptance of the checkpoint's draft head against the target, both in the reference's arithmetic.
#pragma once

// stdin: rows "LABEL PROMPT COUNT ID...". Per row one JSON line with the token IDs, the target's greedy token after each
// prefix (target[t] follows ids[0..t]) and the draft head's token for position t + 2 from (hidden t, ids[t + 1]).
// variants: draft-head readings to compare (bound_mtp.h), each its own JSON line per row (label gets ":variant" when
// more than one). The target runs once per row.
void mtp_accept(const char *directory, const unsigned *variants, unsigned count);
