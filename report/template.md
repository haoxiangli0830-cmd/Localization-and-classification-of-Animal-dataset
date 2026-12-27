# Assignment 2 report template: localization and classification of animals

## How to use this template

Each subsection has three parts:
- **❓ Question:** answer it in your own words. Your answer *is* the content of that subsection.
- **🎯 Test link:** the grading questions (G1 to G13 below) that this subsection prepares you for.
- **🧭 How to answer:** what a complete answer includes, and where in the code to find it.

**Rule for every number:** write it as *value → how it was computed (which set, which formula, how many runs) → what it means*.

---

## The 13 grading questions (Assignment 2 test)

| ID | Criterion | Grading question |
|---|---|---|
| G1 | Problem formulation | Is the network setup appropriate for the learning task? |
| G2 | Problem formulation | Are loss, performance metrics, baseline aligned with the problem and data? |
| G3 | Problem formulation | Is preprocessing consistent with the model used? |
| G4 | Methods | Are preprocessing, metrics, tuning described sufficiently well? |
| G5 | Methods | Would you be able to rebuild the network based on the description? |
| G6 | Methods | Is the final model(s) chosen after tuning the hyperparameters? |
| G7 | Methods | Are the reasons for selecting the final model(s) sound? |
| G8 | Performance | Can we address the performance with the information provided? |
| G9 | Performance | Does the best model outperform the specified baseline according to a consistent performance metric? |
| G10 | Results | Are the results presented sound and statistically significant? |
| G11 | Results | Is the interpretation of the training curves and performance metrics correct and complete? |
| G12 | Results | Are there ideas on what the model is good or bad at? |
| G13 | Code | Where do you define your loss function? |

### Which subsection answers which grading question

| Grading question | Report subsections |
|---|---|
| G1 network setup appropriate | 1.1, 4.2, 4.3 |
| G2 loss / metrics / baseline aligned | 1.3, 1.4, 3.1, 4.4 |
| G3 preprocessing consistent with model | 2.2, 2.3 |
| G4 preprocessing, metrics, tuning described | 1.3, 2.2, 2.3, 5.1 to 5.4 |
| G5 rebuild the network | 4.1, 4.5 |
| G6 final model chosen after tuning | 2.4, 5.0, 5.5 |
| G7 reasons for selection sound | 5.2 to 5.5, 7.2 |
| G8 performance addressable with given info | 2.4, 6.2, 8 |
| G9 outperforms baseline, consistent metric | 3.1, 3.2, 6.2 |
| G10 sound and statistically significant | 2.4, 6.3 |
| G11 curves and metrics interpreted correctly | 6.1, 5.2 to 5.4 |
| G12 good or bad at | 6.4, 6.5, 7.1 |
| G13 where is the loss defined | 4.4, 4.6 |

---

## 1. Problem formulation

### 1.1 Task
**Question:** What exactly does my model have to do with one image? What goes in, what comes out, and what *type* of learning problem is each output?
**Test link:** G1
**How to answer:**

Each image contains exactly one animal. For every image, the model must answer two questions:

- What is it? One of 5 classes: bird, cat, cow, dog or horse. The target is categorical, so this is a classification problem.
- Where is it? One bounding box around the animal. The target is 4 continuous numbers, so this is a regression problem.

Input: one RGB image as a tensor of shape 3 × 224 × 224 (channels × height × width).

Output: (1) 5 class scores (logits), where the predicted class is the one with the highest score, and (2) 4 box coordinates, normalised to [0, 1] as fractions of the image width and height.

### 1.2 Data
**Question:** What does the dataset look like, and which properties of it will affect my choices later?
**Test link:** G2, G4
**How to answer:**

The dataset contains 3,179 RGB JPEG images, all already 224 × 224 pixels. A file metadata.json gives, for every image, its class and its bounding box in pixel coordinates [xmin, ymin, xmax, ymax], with values between 0 and 224. For example:
"2007_000063.jpg": {"class": "dog", "bbox": [55, 69, 170, 164]}

Classes are imbalanced:


| class | images | share |
| :--- | ---: | ---: |
| dog | 1,096 | 34.5% |
| cat | 967 | 30.4% |
| bird | 614 | 19.3% |
| horse | 348 | 10.9% |
| cow | 154 | 4.8% |

Dog is about 7 times more common than cow.

Boxes are usually large. The median box area, as a fraction of the image, is 0.55 for cats, about 0.42 for dogs and horses, 0.35 for cows and only 0.22 for birds. The median training box [0.188, 0.174, 0.826, 0.906] covers most of the image.

Consequences for later choices:

- The imbalance means accuracy alone is misleading, so I also report macro-F1 (Section 1.3) and use stratified splits (Section 2.1).
- Because boxes are large, a constant "median box" already overlaps the true box quite well, so it's a meaningful baseline (Section 3.1).
- Birds have small boxes, which may make them harder to localize (tested in Section 6.4).

### 1.3 Performance metrics
**Question:** Which metrics do I use for the class and for the box? How is each one computed, and why is each the right one for *this* data?
**Test link:** G2, G4
**How to answer:**
- For each metric give: name, formula, range, and what a value of 1 and of 0 means.
- Explain why accuracy alone is not enough here (link to 1.2).
- Explain "macro" in macro-F1: what is averaged, and with which weights.
- Define IoU with a formula and a tiny worked example with made-up boxes.
- Explain the IoU > 0.5 share and why 0.5 is used.
- Define the **selection score**: which numbers it adds, on which set, and why one combined number is needed.

All metrics are computed in evaluate (cell 8). IoU is computed by box_iou (cell 5).


| Output | Metric | Definition | Range |
| :--- | :--- | :--- | :--- |
| Class | Accuracy | correct predictions / all images | 0 to 1 |
| Class | Macro-F1 | F1 = 2·P·R/(P+R) per class, averaged over the 5 classes with equal weight | 0 to 1 |
| Box | Mean IoU | area(pred ∩ true) / area(pred ∪ true), averaged over images | 0 (no overlap) to 1 (perfect) |
| Box | IoU > 0.5 share | share of images with IoU > 0.5 | 0 to 1 |



Why macro-F1 and not only accuracy: the classes are imbalanced (Section 1.2). Always predicting "dog" gives 0.346 test accuracy but a macro-F1 of only 0.103. Dog gets F1 = 0.514 and the other four classes 0, so the average is 0.514 / 5 = 0.103. Macro-F1 gives every class the same weight, so ignoring a rare class like cow is penalised.

Why IoU: it measures how well the predicted and true boxes overlap, independent of image size, and it's the standard metric for localization. Example: true box [0.2, 0.2, 0.6, 0.6] and predicted [0.3, 0.3, 0.7, 0.7] give overlap 0.3 × 0.3 = 0.09 and union 0.16 + 0.16 − 0.09 = 0.23, so IoU = 0.39. A shift of a quarter box-width already drops IoU below 0.5. IoU > 0.5 is the usual threshold for a "correct" detection, so its share is reported alongside the mean.

Selection score = validation IoU + validation macro-F1. Model and epoch choices need one number. Both metrics lie between 0 and 1, so their sum weights localization and classification equally. It's computed only on the validation set, so the test set stays untouched.


### 1.4 Alignment check
**Question:** For each part of my setup (loss, metric, baseline), what in the problem or the data justifies it?
**Test link:** G2
**How to answer:**
- Make a small table: *component → target type / data property → why it fits*.
- Include the class loss, box loss, class metric, box metric, class baseline and box baseline.
- State explicitly that the baselines are scored with the **same metrics on the same images** as the model.

---

## 2. Data split, preprocessing and protocol

### 2.1 Split
**Question:** How did I divide the data into train, validation and test, and why this way?
**Test link:** G4, G8
**How to answer:**
- Fractions and resulting sizes for each split (cell 2 prints them).
- What "stratified" means, and why it matters with imbalanced classes.
- Which seed fixes the test split, and the fact that the test set never changes.
- What each split is used for: train → ?, validation → ?, test → ?

### 2.2 Preprocessing
**Question:** What happens to every image and every box before it enters the network, and why must it match what ResNet-18 expects?
**Test link:** G3, G4
**How to answer:**
- List the steps in order (cell 3): RGB conversion, size check, `to_tensor`, normalisation, box scaling.
- For normalisation: give the mean/std used and say *where they come from*.
- Explain what would go wrong with a frozen pretrained backbone if the input statistics were different.
- Explain why the backbone's BatchNorm is kept in eval mode (the `train()` override in cell 7).
- Explain why boxes are divided by 224, and link this to the box head's output range.

### 2.3 Data augmentation
**Question:** Which augmentations do I apply, to which split, and how does each one change the box?
**Test link:** G3, G4
**How to answer:**
- List each augmentation with its probability or strength.
- For the flip: write the box formula and do one small numeric example.
- For colour jitter: say why the box does *not* change.
- Say which splits get augmentation and which don't, and why.

### 2.4 Experimental protocol
**Question:** In what order did I tune, choose and test, and how do I turn several runs into one reported number with an uncertainty?
**Test link:** G6, G8, G10
**How to answer:**
- Write the protocol as numbered steps: tune → fix → repeat runs → test → report.
- Which seeds the final runs use, and what changes between runs (split, initialisation, shuffle).
- Write the formulas for SD and SE, explain the difference, and explain why `ddof=1`.
- Say clearly at which step the test set is first used.

---

## 3. Baselines

### 3.1 Dummy baselines
**Question:** What score could I get *without looking at the image at all*, and why are these the minimum my model must beat?
**Test link:** G2, G9
**How to answer:**
- Define the class baseline and the box baseline precisely: what is predicted, and computed from which split.
- Explain why the median and not the mean (or the full image).
- Report the scores on validation (cell 6) **and** on test (cell 17), with the same metrics as the model.
- Show *why* the class baseline gets the accuracy and macro-F1 it gets (a short calculation).
- Explain why the box baseline is already fairly high (link to box sizes in 1.2).

### 3.2 Untrained model (sanity check)
**Question:** What does my model score *before any training*, what should it score in theory, and what does this prove about my pipeline?
**Test link:** G9 (and G13 indirectly: it shows the loss is wired correctly)
**How to answer:**
- Say which model is tested, with which weights random, and on which set (cell 9).
- Derive the expected class loss for uniform guessing (ln of the number of classes), step by step.
- Compare the expected and measured loss, and explain any small difference.
- Explain what the accuracy and IoU of the untrained model tell you.
- End with what this check rules out (bugs, label mismatch, leakage).

---

## 4. Model and training

### 4.1 Architecture, layer by layer
**Question:** Could a classmate rebuild my exact network from this subsection alone? Which layers, in which order, with which shapes and parameter counts?
**Test link:** G5
**How to answer:**
- **Backbone:** which network, which pretrained weights, which layers are kept/removed, output shape, frozen or not.
- **Class head:** table with *layer → output shape → number of parameters* (include Flatten, Dropout, Linear, ReLU, in order).
- **Box head:** same table, including the 1×1 conv, Flatten, Dropout, Linear, ReLU, Sigmoid, and the conversion to corners.
- Compute each parameter count by hand (weights + biases) and check the total against what cell 7 prints.
- Add a diagram with shapes (image → feature map → two branches → outputs).

### 4.2 Why this architecture fits the task
**Question:** Why two heads, why a frozen pretrained backbone, and why does each head read different features?
**Test link:** G1
**How to answer:**
- Link the two heads to the two outputs from 1.1.
- Give the reasons for freezing, linked to dataset size and compute. Be careful not to claim something you didn't test (you never trained from scratch or fine-tuned).
- Explain what average pooling keeps and throws away, and why that suits one task but not the other.
- Explain what the 1×1 conv does and why it's needed before flattening (do the parameter arithmetic with and without it).

### 4.3 Box parametrisation
**Question:** What exactly does the box head output, why a sigmoid on (cx, cy, w, h) instead of on the corners, and why are boxes clamped in `evaluate`?
**Test link:** G1, G5
**How to answer:**
- Write the conversion from (cx, cy, w, h) to corners.
- Explain what the sigmoid guarantees (and what it does *not* guarantee for the corners).
- Give one numeric example where a corner leaves [0,1], and link it to the `clamp(0, 1)`.

### 4.4 Loss function
**Question:** Where is my loss defined, what are its parts, what does each part train, and what does the box weight actually do?
**Test link:** G13, G2, G1
**How to answer:**
- **Where:** function name and cell, and every place it's called (training and evaluation).
- Write the full formula with all symbols explained.
- Explain why cross-entropy receives logits, not probabilities.
- Do one worked example: made-up logits → softmax → CE, and a made-up box pair → L1 → total loss.
- Explain the role of `BOX_WEIGHT`, and honestly when it matters and when it doesn't (do the two heads share trainable weights in your final model?).

### 4.5 Training procedure
**Question:** How is the model trained step by step, with which settings, and which epoch's weights do I keep?
**Test link:** G5, G4
**How to answer:**
- Table of settings: optimiser, which parameters it receives, learning rate, epochs, batch size, dropout, weight decay.
- Describe one training step in order (`zero_grad` → forward → loss → `backward` → `step`).
- What happens after each epoch (validation in eval mode).
- How the best epoch is chosen and stored, and why this acts like early stopping.

### 4.6 Code map
**Question:** Where in my submitted code is each part of the pipeline?
**Test link:** G13 (and all code-consistency checks)
**How to answer:**
- A table: *component → function/variable name → cell number*.
- Cover at least: data reading, split, dataset/preprocessing, loaders, IoU, baselines, model, **loss**, evaluate, sanity check, training loop, plots, lr grid, model comparison, final runs, test evaluation, per-class analysis, inference plot.

---

## 5. Hyperparameter tuning (evidence → decision)

### 5.0 Selection rule
**Question:** Which rule decides between candidates, was it fixed before seeing the results, and does the code apply it automatically?
**Test link:** G6, G7
**How to answer:**
- State the score, the set it's computed on, and how the best epoch per run is chosen.
- State the tie-breaking policy.
- Name the variables in the code that store each decision (`BEST_LR`, `BEST_MODEL`, `FINAL_CONFIG`).

### 5.1 Learning rate
**Question:** Which learning rates did I try, what stayed fixed during this experiment, what happened at each one, and which did I choose?
**Test link:** G4, G6, G7, G11
**How to answer:**
- What was fixed: head type, epochs, regularisation, seed.
- The results table from cell 12.
- For **each** lr, one sentence of interpretation (too large, too small, overfitting, …), supported by the epoch logs.
- How big is the margin between the top two, compared with run-to-run noise?

### 5.2 Head type
**Question:** How do the pooled, spatial and hybrid heads compare, and what explains each one's strengths and weaknesses?
**Test link:** G7, G11
**How to answer:**
- The comparison table from cells 13 and 14 (val and train metrics).
- Why one head is weak at boxes (link to 4.2).
- Why another head overfits the classification: use the train/val loss table printed in cell 14, and say which loss rises and which stays flat.
- Why the hybrid is the logical combination.

### 5.3 Regularisation
**Question:** Did dropout and weight decay help, how can I see it, and is the difference larger than noise?
**Test link:** G7, G11
**How to answer:**
- The table rows for hybrid, + dropout, + dropout + weight decay.
- Which numbers show reduced overfitting (look at val class loss and the train/val accuracy gap).
- Why train accuracy can end up *below* validation accuracy.
- Whether the weight-decay difference is meaningful, and what the rule decides.

### 5.4 Decision table
**Question:** What was every decision, which options did I compare, what evidence decided it, and how strong was that evidence?
**Test link:** G6, G7
**How to answer:**
- One row per decision: *decision → options → scores → chosen → strength of evidence*.
- Be honest where it was a near-tie.

### 5.5 Final configuration
**Question:** What is my final model, and how do I know it was chosen only from validation results?
**Test link:** G6, G7
**How to answer:**
- Copy the final configuration exactly as cell 15 prints it.
- State that the test set was not used before this point.

---

## 6. Results

### 6.1 Training curves and metric progression
**Question:** What do my two curve figures show, panel by panel, and why does each curve behave the way it does?
**Test link:** G11
**How to answer:**
- First explain **how** the curves are made: when the training points are measured (during the epoch, dropout on, augmentation) vs validation (after the epoch, eval mode), and what the shaded band is.
- For each panel (total loss, CE, L1, IoU, accuracy, macro-F1): the trend, where it levels off, the train/val gap.
- Explain any "weird" behaviour (validation below training) with a reason, not just a description.
- Is there over- or underfitting? Which panel shows it?
- Link the best epochs of the 5 runs to where the curves flatten.

### 6.2 Test performance vs baselines
**Question:** How well does the final model do on the test set, and does it beat every baseline on the same images with the same metric?
**Test link:** G8, G9
**How to answer:**
- One table: metric → baseline → untrained → final model (mean ± SE) → individual runs (from cells 16 and 17).
- For the main metric, write the full *value → how → meaning* sentence.
- Compare test with validation, and say what it tells you about overfitting to the validation set.

### 6.3 Statistical significance
**Question:** Is the improvement over the baseline real or could it be luck, and what does my uncertainty measure *not* cover?
**Test link:** G10
**How to answer:**
- Compute the gap to the baseline and express it as a number of standard errors.
- Mention the worst single run vs the baseline.
- Explain what the SE captures (which sources of randomness) and what it does not (all runs share one test set).
- Name a method that would cover the missing part, without claiming you did it.

### 6.4 Per-class analysis
**Question:** Which classes does the model classify and localize well or badly, and what explains the differences?
**Test link:** G12
**How to answer:**
- The per-class table (precision, recall, F1, IoU, box area) and the confusion matrix (cell 17).
- Compare classification difficulty with localization difficulty: are they the same classes?
- Link IoU to box size with a small numeric example (same pixel error, small vs large box). Call it a hypothesis if it's not proven.
- For the weakest class: which classes is it confused with, and give at least two reasons (number of training examples, visual similarity, small test count).
- Explain why macro-F1 is lower than accuracy.

### 6.5 Inference plot
**Question:** How were the example images chosen, and what do the good and bad cases show about the model?
**Test link:** G12, G11
**How to answer:**
- Explain the selection logic in cell 18 (random images + which failure types).
- Explain how to read the plot (box colours, title contents, red titles).
- Describe 2 to 3 good cases and each failure case **from your own plot**, with a likely reason.
- Comment on confidence: is a high probability always right?

---

## 7. Discussion

### 7.1 Strengths and weaknesses
**Question:** In one overview, what is my model good at and bad at, and what evidence supports each point?
**Test link:** G12
**How to answer:**
- A two-column table: good at | bad at. Every row points to a number or figure from Section 6.

### 7.2 Limitations
**Question:** What can my experiments *not* conclude, and where could my choices be wrong?
**Test link:** G7, G10
**How to answer:**
- Think about: the single test set, near-tie decisions from single runs, the sequential (not full-grid) search, the missing fine-tuning or from-scratch comparison, one box per image, and class imbalance not handled in the loss.

### 7.3 Next steps
**Question:** What would I try next, and which specific weakness does each idea target?
**Test link:** G12
**How to answer:**
- Write 3 to 4 ideas, each as *idea → weakness it fixes → why you expect it to help*.

---

## 8. Reproducibility
**Question:** Could someone else rerun my code and get the same numbers, and what do they need?
**Test link:** G8
**How to answer:**
- Seeds (which ones, and what each controls), hardware, library versions (cell 0 prints torch), data paths, how to run, where the outputs are saved.
- Mention the limit: small GPU nondeterminism.

---

## Appendix
**Question:** Which numbers and figures do I need to have at hand during the test?
**Test link:** all
**How to answer:**
- A one-page "numbers to remember" table.
- The lr-grid table and any extra tables that didn't fit in the main text.
- For each section, write 2 to 3 questions an examiner could ask and a 3-sentence answer to each.
