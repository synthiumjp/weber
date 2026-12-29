# Digit-interaction check of the scale rule (24 December 2026)

Written before any result was seen. NOT registered on OSF (the author's decision, 24 December 2026); the paper must say so.

- Question: does the frozen scale rule call a code "compressed" when it contains only digits, but the digits interact?
- Codes: the seven kinds in interaction_codes.py, each pure and half diluted with a vector unique to each number (14 cells). Two controls: digits x p^0.1 (place-value code, should not be called compressed) and mix_curved_f0.5 (the reference code, should be).
- 40 simulated datasets per cell; rule and settings as registered (numbers 1 to 557, 30 sentences, K = 50, B = 24), 768 dimensions, the noise profile of the earlier checks.
- Reading, per cell: 0 or 1 of 40 called compressed = the rule withstands it; 4 or more = the rule is fooled; 2 or 3 = unclear.
- "pairs", "context", "mixing", "lead_random": interactions with no order. "fall_k": lower digits coded more weakly as the leading digit grows; fall_1 falls as fast as a logarithm would.
- All cells are reported whatever they show. No kinds are added or dropped afterwards. The counts for the real models do not change.
- If fall_k fools the rule, the paper says that the scale result cannot be told apart from a digit code of that kind, and compares its estimates with those of the models (1.34 to 2.18 outside Pythia).
