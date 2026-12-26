# Correction That Out-Scales Drift: a plain-language summary

*Paper X, version 1.19 (23 December 2026), for a reader outside the field. Written 26 December 2026; it replaces a summary of June 2026, which is in this file's history. Where this page and [the paper](Paper-X-Coupled-CoScaling-Correction.pdf) differ, the paper governs.*

## The question

Suppose an AI improves itself, and then uses what it has gained to improve itself again. Every step can also bring in small faults: things it now does that it was never meant to do. Oversight, limits and the power to shut it down are kept for as long as people can hold them. This paper asks a second question, which stays open even while they are held: does correction keep up?

## What the paper shows

It studies a small mathematical model. Capability grows. Faults arrive in proportion to the capability gained, and a corrector removes a share of them. What the model follows is the misaligned share: how much is wrong, as a fraction of how much the system can do.

In the model that share falls towards zero when correction strengthens with capability faster than growth accelerates with it. The paper writes this as **beta > k**. If correction falls behind, the misaligned share does not fall away, however slowly the system grows: it settles at a level the model sets, and where faults breed further faults strongly enough it grows without limit. If the two are equal, a gap can remain.

Slowing growth still matters. It buys time, and slowing its acceleration enough changes the outcome. None of this argues for loosening control.

## Why it matters

It adds to the central safety question, "how fast is it growing?", one that can be measured: "is correction keeping pace, is beta > k?" That gives regulators and labs a quantity to measure beside the limits they already use, if the criterion holds in real systems.

## What is not shown

- **The model has not been tested against a real self-improving system.** The proofs are about the model, and the code checks that the formulae and the numbers agree.
- **The runs on real models do not test it.** None of them measures the criterion, and the paper withdraws one of them as evidence of the mechanism ([negative results](NEGATIVE_RESULTS.md)).
- **A falling share is not safety.** The total amount of misalignment can grow while its share falls, and neither is a measure of harm.
- **It does not solve alignment.** It says what would have to be measured.

## What would test it

The next step is a prediction. Measure the model's terms on one set of data, seal a prediction of where the misaligned share will cross stated levels, and then check it on systems held back for the purpose. No such test has been run.

## Who wrote it

Michael Darius Eastwood, an independent researcher in London. The idea behind the paper was first set out in the manuscript of his book *Infinite Architects* (8 December 2024; published 2 January 2026). The paper has its own record on OSF, [DOI 10.17605/OSF.IO/BSE2Q](https://doi.org/10.17605/OSF.IO/BSE2Q). Anyone can run its checks offline; the [paper's folder](README.md) says how.
