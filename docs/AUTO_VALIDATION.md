# Automatic mast validation

Load a mast file and get validated data, with a reason for everything that was removed. Code: windscope/autoqc.

## How a reading is judged

1. Rules (qc.py) remove what is certainly wrong: no signal, one value repeated, impossible values, spikes.
2. A model removes what rules miss, such as a cup that still turns but reads 20 % low. For each sensor WindScope predicts what
   it should read from the other sensors on the mast, by wind direction and day or night, and measures how far off it is now, over
   3 hours, a day and two weeks. Gradient-boosted decision trees turn these measurements into a probability of a fault.
3. Long periods where the model is not sure are called doubtful. Each has a suggested answer, already used in the files. The AI (Groq)
   can settle them, or you can.

A probability of 0.90 or more is removed (0.95 for vanes), together with neighbouring readings above 0.50. From 0.35 it is a doubt.
Doubts shorter than 24 h are settled by the model at 0.50. The limits were chosen on made-up masts that are used neither for training
nor for the results below.

## What it learned from

It starts with 240 made-up masts (simulate.py) with planted faults, so the right answer is known for every reading. The Accuracy
tab adds real ones: give the raw file and the file you cleaned in WindPRO, and each reading you removed becomes an example of a
fault. Those examples stay in ~/.windscope/masts on your computer, outside this repository. Every real mast is scored before the
model learns from it, which is the honest measure of how it does on a new one.

## Results on 40 other made-up masts

                      rules only   automatic   raised as doubtful   healthy readings removed
    Anemometers          17.3 %      91.8 %          3.4 %                 0.21 %
    Vanes                27.5 %      38.7 %         28.0 %                 0.21 %

The first three columns are shares of the faulty readings. These are planted faults. They do not say how well it does on real masts.
Repeat with: python -m windscope.autoqc.evaluate

## What the AI gets

Only the evidence for the doubtful periods: sensor type, height, month, hours, error before, during and after. No data, site name,
coordinates or exact dates. It may answer remove, keep or unsure. An answer that quotes a number it was not given is ignored.
Periods are sent eight at a time to stay inside the limits of Groq's free tier.

## Limits

- One vane, or two that disagree: nothing on the mast shows which is right, so it asks or says nothing.
- One anemometer: only the rules and its own behaviour help.
- An error that was there from the first day looks normal to the model.
- When both anemometers at one height go wrong together, the others are outvoted. The demo mast has 12 such hours, on 3 July 2025, and
  they are missed.
- Without a vane, mast shadow cannot be told from a slow sensor, so expect more doubtful periods.
- Temperature, pressure and humidity use the rules only.
- Readings that WindPRO disables on every sensor at once, because one failed, teach the model that healthy sensors were faulty.
  Disable per sensor where you can.
