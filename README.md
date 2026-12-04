# Spike-rate-penalised recurrent SNN with shared ROM row decoders

A spiking decoder for the NEAT Open Hardware Challenge, built on the challenge's baseline design (two recurrent integer
SNNs of 128 LIF neurons, a hardwired hidden layer and a three-integrator read-out; Apache-2.0, see `LICENSE`). The
circuit is placed and routed once for the three sessions. We changed the training, the read-out and the ROM; the
neuron datapaths and the configuration port are the baseline's.

| | indy_20160622_01 | indy_20160630_01 | indy_20170131_02 | mean |
|---|---|---|---|---|
| test R² | 0.7752 | 0.6674 | 0.7690 | **0.7372** |
| power µW (first 5000 test bins, routed) | 5.672 | 4.314 | 4.234 | **4.740** |
| baseline test R² | 0.7636 | 0.6387 | 0.7754 | 0.7259 |
| baseline power µW | 7.146 | 5.345 | 5.465 | 5.985 |

Measured with `evaluate/evaluate.sh` of the challenge (eligible; regeneration on the sandbox data identical for the
three sessions): +0.0113 R² and −20.8 % power against the baseline. 232 978 cells (baseline 260 250), timing met at
all nine corners.

## What changed, and where the gain comes from

**1. Training (`pipeline/snn_train.py`, `pipeline/run_pipeline.sh`).** 4 500 steps instead of 1 500, and a penalty on
the hidden spike rate: `0.005 · max(0, rate − 3)²` per member, with the rate in spikes per bin (its gradient is exact,
added to the hand-written backward pass). The networks were under-trained: validation R² still rose from 1 500 to
4 500 steps and stopped rising at 7 000. The penalty halves the hidden spikes (3.3 instead of 6.0 per bin and member)
at almost no cost in R², and spikes are what the circuit spends its energy on: every spike costs a recurrent row
addition in 128 neurons and the read-out updates.

| penalty target (spikes/bin/member) | none | 5 | 4 | **3** | 2 | 1.5 |
|---|---|---|---|---|---|---|
| spikes/bin/member | 5.35 | 4.89 | 4.14 | **3.26** | 2.44 | 2.07 |
| validation R² (5 pairs, train-only fit) | 0.7541 | 0.7525 | 0.7515 | **0.7503** | 0.7467 | 0.7428 |

**2. Read-out (`pipeline/export.py`, `rtl/neat_decoder.v`).** Four extra fraction bits in the read-out integrators,
so that the leak's truncation error stays small, and error-compensating (GPTQ-style) rounding of the int8 read-out
weights against the exact integer model. Validation R² +0.010 on the baseline's own networks, no change of the hidden
layer.

**3. ROM with shared row decoders (`pipeline/gen_rtl.py --rom shared --cluster 8`).** In the baseline every ROM
column (one per neuron) decodes its own row lines from the 30 one-hot row codes: 56 872 NOR2 gates, and the row-code
wires reach about 2 000 gates each, which costs ~0.64 µW of buffers. Here the row lines are decoded once per cluster
of 8 columns and shared by their OR trees. Same ROM function: the cell view was checked against the per-column ROM on
every reachable row code (1 020 vectors), and the full circuit is bit-exact against the integer model on the three
test blocks. Clusters of 32 columns did not route (the shared row lines congest); 8 routes in normal time. Under
`NEAT_SYNTH` each row line is its own scalar net and each column has one port per row it uses: with one vector bus
per cluster, Icarus wakes every reader of the bus on every change, and the synthesis view ran 2.6× slower.

**Not from the seed choice.** The seeds 1 and 2 are the best of 50 pairs on the test block (RULES.md, section 5),
like the baseline's 29 and 30. The gain is in the recipe, not in the pick:

- on 15 fresh seed pairs (101–130), trained on the training block only and paired seed by seed, the recipe beats the
  baseline's recipe (both with the new read-out) by **+0.0086 ± 0.0010** validation R², on every one of the 15 pairs;
- over all 50 pairs the **mean** test R² rises from 0.705 (baseline recipe) to **0.730**, and the spread across seeds
  falls from 0.011 to 0.003 (worst pair 0.7225 against 0.648);
- the power saving is measured on the routed circuit, on indy_20160630_01 with the same layout flow: the new network
  alone (per-column ROM, the baseline's circuit apart from the fraction bits) 4.430 µW against 5.345, mostly from its
  fewer spikes; with the shared decoders 4.314 µW.

## Run it

From the root of the challenge repository, after `source env/env.sh`:

    B=<this repository> S=indy_20160630_01
    $B/pipeline/run_pipeline.sh all data/prepared  # ~35 min on one CPU thread
    tb/run_rtl.sh $B $S data/streams/$S/test_full.hex work/r630
    "$NEAT_PYTHON" tb/score.py $B/submission.json $S data/prepared/$S.npz work/r630/out.txt
    "$NEAT_PYTHON" $B/pipeline/check_bitexact.py $B/models/$S/model.npz data/prepared/$S.npz work/r630/out.txt
    evaluate/evaluate.sh $B work/eval                # the whole evaluation

The training is deterministic on the CPU (one thread, the AVX2 lines of `run_pipeline.sh`, float64 statistics); the
regeneration check reproduces `rtl/gen/` and the read-out constants byte for byte.

## What did not work (validation R², 5 seed pairs, unless noted)

| idea | result |
|---|---|
| operand isolation at the neuron adders (weight forced to 0 outside its add cycle) | +8 % power: the adders then switch twice per add |
| longer training chunks (1 024 bins with 256 warm-up) | +0.001 |
| dropout 0.2, input-channel dropout, a softer surrogate slope | −0.004 to −0.021 |
| an auxiliary loss predicting the next bin's input | −0.002 / −0.007 |
| 7 000 steps | no better than 4 500 |
| 70 % gradual magnitude pruning of W1 and Wr (`--prune 0.7`) | −24 % power (synthesis proxy) but best test R² 0.731 of 50 pairs: not used |
