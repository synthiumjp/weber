# Example prompts, one per frame

Pair 128 and 384, probe 241, assignment 0 (low anchor carries the first label), order 0 (`LHHLHLLH`). The model is run on the text shown; the two scored tokens are the labels with a leading space. Assignment 1 swaps the two labels. Then one example of assignment 1 with order 1.

## Frame 1: template T1, labels arb

```
Number 128: red
Number 384: blue
Number 384: blue
Number 128: red
Number 384: blue
Number 128: red
Number 128: red
Number 384: blue
Number 241:
```

Scored: logit(" blue") − logit(" red") (label of the high anchor minus label of the low anchor).

## Frame 2: template T1, labels sem

```
Number 128: low
Number 384: high
Number 384: high
Number 128: low
Number 384: high
Number 128: low
Number 128: low
Number 384: high
Number 241:
```

Scored: logit(" high") − logit(" low") (label of the high anchor minus label of the low anchor).

## Frame 3: template T2, labels arb

```
Input: 128
Output: red

Input: 384
Output: blue

Input: 384
Output: blue

Input: 128
Output: red

Input: 384
Output: blue

Input: 128
Output: red

Input: 128
Output: red

Input: 384
Output: blue

Input: 241
Output:
```

Scored: logit(" blue") − logit(" red") (label of the high anchor minus label of the low anchor).

## Frame 4: template T2, labels sem

```
Input: 128
Output: low

Input: 384
Output: high

Input: 384
Output: high

Input: 128
Output: low

Input: 384
Output: high

Input: 128
Output: low

Input: 128
Output: low

Input: 384
Output: high

Input: 241
Output:
```

Scored: logit(" high") − logit(" low") (label of the high anchor minus label of the low anchor).

## Frame 2, assignment 1 (labels swapped), order 1 (`HLLHLHHL`)

```
Number 384: low
Number 128: high
Number 128: high
Number 384: low
Number 128: high
Number 384: low
Number 384: low
Number 128: high
Number 241:
```

Scored: logit(" low") − logit(" high").
