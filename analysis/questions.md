Your design supports analyses at three levels: learning, test-phase priming, and where the eyes go. Below is what each can test, which columns it uses, and what limits it.

## 1. Learning phase (about 96–160 trials per person, with feedback)

| Analysis | Question | From |
|---|---|---|
| **Learning rate** | How fast do people reach 90%? Blocks to criterion, and accuracy per block. | `phase`, `block`, `outcome` |
| **Which objects are learned first** | Are some objects learned faster? Does that relate to their place in the lattice (for example, how many "extent 3" partners an object has)? | `targetObj`, `targetAttrs`, `outcome` |
| **Structure of errors** | When people pick the wrong name, is it conceptually close to the target (more shared attributes, smaller join extent) more often than chance? | `selectedAttrs`, `targetAttrs` |
| **Confusion matrix and lattice distance** | Build an 8 × 8 table of how often each object is mistaken for each other one. Then compare it with two predicted distance tables: one from shared attributes (feature overlap), one from FCA (extent size of the join). Which predicts the confusions better? This is a form of representational similarity analysis: comparing two tables of pairwise similarity. | the same columns, all participants |

## 2. Test phase (65 trials per person, no feedback, balanced transitions)

| Analysis | Question | From |
|---|---|---|
| **Priming by relation** | Is latency or search time shorter when the previous target is related? (Your Spearman and Friedman tests.) | `transition`, `leaveCentre_ms`, `dwellStart_ms` |
| **Feature overlap or concept structure** | **The key test.** "2 shared, extent 2" and "2 shared, extent 3" have the same feature overlap but different concept structure. A difference between them can't come from counting shared features alone. | the same |
| **Direction of priming** | Is A→B different from B→A? In your context, every object has exactly 3 attributes, so no object concept lies above another. The shared-attribute and extent measures are symmetric. A direction effect would therefore need another explanation, such as visual salience. | `previousObj`, `targetObj` |

## 3. Eye movements (both phases)

| Analysis | Question | From |
|---|---|---|
| **First fixation** | Is the first name looked at the target more often after a related previous target? | `fixatedObj`, `onset_ms` |
| **Looks at distractors** | During search, do people look at names whose objects are conceptually close to the target, or to the previous target, more than at distant ones? This tests the lattice through looking, not only through speed. | `fixatedAttrs`, `targetAttrs`, `previousAttrs`, `duration_ms` |
| **Scanpaths** | Do search paths follow the concept structure? | `fixatedObj` in order |

## Things to control for, and limits

1. **Position on the ring.** Previous and current target names may sit next to each other, which can speed up the response for a spatial reason, not a conceptual one. Add the ring distance (from `previousSlot` and `targetSlot`) as a control.
2. **Visual salience.** Feature mapping 2 is now identical to mapping 1, so every participant sees the same feature for each attribute. Effects of a specific attribute can't be separated from effects of its visual feature.
3. **Few trials per cell.** Each person has about 12 trials in each extent group in the test phase. A **mixed-effects model** on single trials would use all the data better than per-person averages. That is a regression with a random effect for each participant, for example: log latency ~ shared attributes + extent + ring distance + (1 | participant). It can also include the ring-distance control and the target object in one model.
4. **Post-task answers.** `q1Pattern`, `q2Strategy` and `q3Features` in the session files could be compared with each person's priming or learning, for example: did people who noticed a pattern show stronger effects?

The test-phase priming analysis and the feature-overlap-or-concept-structure test are the ones your design was planned for. Everything else is exploratory and should be reported as such. Which of these would you like to work on next?