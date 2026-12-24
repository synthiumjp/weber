# Ordered digits that interact: a second check of the scale rule (24 December 2026)

Written before any result was seen. NOT registered on OSF (the author's decision, 24 December 2026); the paper must say so.
It follows four outside reviews and the first check (digit_interaction/), in which digits were unrelated to each other and 0 of 560 datasets met the criterion.

- Question: does the frozen scale rule call a code "compressed" when it contains only digits, the digits are ordered (4 is closer to 5 than to 9), and they interact?
- Codes: the same seven kinds of interaction, with ordered digits (ordered_codes.py), each pure and half diluted with a vector unique to each number (14 cells). Control: place_ordinal, ordered digits that do not interact (should not be called compressed). The positive control of the first check (40 of 40) uses the same seeds and is not repeated.
- 40 datasets per cell; rule, settings, range (1 to 557), dimension and noise as in the first check.
- Outcomes per cell. A (main): the frozen rule is met. B: it is met and no place-value structure is found, as in all 11 models that met it. C: the ordinary threshold is met, whatever was found about place value.
- Reading of A and of C: 0 or 1 of 40 = withstands; 4 or more = fooled; 2 or 3 = unclear.
- Structure, checked without noise and without the rule (test_ordered.py; squared tens step in the 100s divided by that in the 400s): fall_k 2.0, 4.0 and 16.0; pairs 1.7; context 1.0; mixing 0.9; lead_random between 0.2 and 4.0 depending on the draw. So the steps shrink by construction in fall_k and also in pairs (the products are centred on 4.5 and the range ends at 557). They do not shrink on average in context, mixing and lead_random.
- What we expect: fall_k should be called compressed at least for large k, because the steps between digits really do shrink as numbers grow; pairs may be. For the other kinds we have no firm expectation.
- What the paper will say. If only fall_k or pairs (shrinking steps) fool the rule: the scale result cannot be told apart from compression built digit by digit. If context, mixing or lead_random fool it: the rule also passes digit codes with no built-in shrinkage; that goes in the abstract, and the main statement becomes a statement about distances, not about a size code. If nothing fools it: the earlier sentence "we expect that some of them would meet the criterion" is withdrawn.
- In every case estimates are compared with those of the models (1.34 to 2.18 outside Pythia).
- All cells are reported whatever they show. No kinds are added or dropped. The counts for the real models do not change. This is the last simulation before the paper is posted.
