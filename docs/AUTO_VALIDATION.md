# Automatic mast validation

Load a mast file and get validated data, with a reason for everything that was removed. Code: windscope/autoqc.

## How a reading is judged

1. Rules (qc.py) remove what is certainly wrong: no signal, one value repeated, impossible values, spikes.
2. A model removes what rules miss, such as a cup that still turns but reads 20 % low. For each sensor WindScope predicts what
   it should read from the other sensors on the mast, by wind direction and day or night, and measures how far off it is now, over
   3 hours, a day and two weeks. Gradient-boosted decision trees turn these measurements into a probability of a fault.
3. Long periods where the model is not sure are called doubtful. Each has a suggested answer, already used in the files. The AI (Groq)
   can settle them, or you can.

When two vanes disagree, the anemometers often show which one is right. The mast shades each boom from one direction, so the ratio of two
anemometers depends on the wind direction. The vane that no longer predicts that ratio is the one that turned.

A probability of 0.90 or more is removed (0.95 for vanes), together with neighbouring readings above 0.50. From 0.35 it is a doubt.
Doubts shorter than 24 h are settled by the model at 0.50. The limits were chosen on made-up masts that are used neither for training
nor for the results below.

## What it learned from

It starts with 240 made-up masts (simulate.py) with planted faults, so the right answer is known for every reading. The Accuracy
tab adds real ones: give the raw file and the file you cleaned in WindPRO, and each reading you removed becomes an example of a
fault. Those examples stay in ~/.windscope/masts on your computer, outside this repository. Every real mast is scored before the
model learns from it, which is the honest measure of how it does on a new one.

## How it is tested

Training uses made-up masts only. Testing uses data it never saw, in three ways.

### 1. Planted faults in real wind

Take 120-day stretches of a clean real mast, damage them in known ways, validate, and compare. The mast is public: the demo data of
brightwind (MIT licence, Copyright (c) 2024 Stephen Holleran), with 6 anemometers and 3 vanes. 12 stretches:

                      rules only   automatic   raised as doubtful   healthy readings removed
    Anemometers           4.5 %      90.5 %          3.4 %                 0.46 %
    Vanes                14.2 %      99.3 %          0.4 %                 0.46 %

Readings that are off by 12 % or more: 95.4 % found. Off by less than 12 %: 69.4 %, so small errors are the weak spot.
What it means for a wind study: the mean speed of a damaged anemometer was off by 3.3 % on average before validation, 3.2 % after
the rules and 0.2 % after the automatic validation (mean of the readings that were left, against the true speed at the same times).

### 2. An engineer's own flags

The same mast comes with the flags its engineer set. The tool never saw them. It found 95.4 % of the flagged readings (rules 80.3 %) and
removed 0.1 % of the ones the engineer kept. Read this with care: three sensors that failed for months make up most of the flagged
readings and are easy. About 75 hours of icing per sensor were mostly missed.

### 3. Other made-up masts

40 masts, not used for training:

                      rules only   automatic   raised as doubtful   healthy readings removed
    Anemometers          17.3 %      91.5 %          3.7 %                 0.27 %
    Vanes                27.5 %      49.1 %         16.9 %                 0.29 %

Vanes are low here because many of these masts have one vane, or two and no way to tell which is wrong.

In all tables the first three columns are shares of the faulty readings. Tests 1 and 3 use faults we planted ourselves, so real faults
may be harder. Only masts that an engineer cleaned show that, which is what the Accuracy tab measures.

Repeat with: python -m windscope.autoqc.realtest (its first lines explain the public mast, and how to plant faults in a mast of your own)
and python -m windscope.autoqc.evaluate

## What the AI gets

Only the evidence for the doubtful periods: sensor type, height, month, hours, error before, during and after. No data, site name,
coordinates or exact dates. It may answer remove, keep or unsure. An answer that quotes a number it was not given is ignored.
Periods are sent eight at a time to stay inside the limits of Groq's free tier.

## Limits

- One vane: nothing to compare it with. Two that disagree: it asks if the anemometers do not settle it, for example when the turned vane
  points where the wind rarely blew before.
- Icing is mostly missed.
- Readings that are off by less than about 12 % are found only about two times in three.
- One anemometer: only the rules and its own behaviour help.
- An error that was there from the first day looks normal to the model.
- When both anemometers at one height go wrong together, the others are outvoted. The demo mast has 12 such hours, on 3 July 2025, and
  they are missed.
- Without a vane, mast shadow cannot be told from a slow sensor, so expect more doubtful periods.
- Temperature, pressure and humidity use the rules only.
- Readings that WindPRO disables on every sensor at once, because one failed, teach the model that healthy sensors were faulty.
  Disable per sensor where you can.
