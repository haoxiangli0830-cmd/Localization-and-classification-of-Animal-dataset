# Report structure

Your assignment grades problem formulation, method understanding, interpretation of results, and code understanding. Model performance is only ~10%, so spend your effort on the reasoning. Your written test also lets you use only your submitted deliverables, so make everything easy to interpret later.

## Sections

**1. Problem formulation**
Your draft is a good start. Add:
- The task type: joint classification (5 classes) and bounding-box regression (4 values).
- Input and output precisely: input is a 3×224×224 tensor, output is 5 class logits plus 4 box coordinates.
- The coordinate convention, `[xmin, ymin, xmax, ymax]`, in pixels or normalized, and which one you regress.
- The metric: IoU for localization, accuracy (or F1) for classification. Define IoU with a formula.
- One sentence on why you chose joint classification + localization.

**2. Data**
- Dataset size, split sizes (train/val/test), and how you split (random seed, stratified or not).
- Class distribution (bar plot).
- Bounding box statistics, such as the distribution of box area and aspect ratio. Many large boxes means a naive "full-image" baseline will already score a decent IoU.
- Preprocessing: normalization (ImageNet mean/std if pretrained) and any augmentation. Remember that geometric augmentations such as flips must also transform the boxes.

**3. Baselines**
You must report these as text, so define them clearly:
- Trivial localization baseline: always predict the mean box (or the full image), and report its mean IoU.
- Trivial classification baseline: predict the majority class.
- Optionally, a simple small CNN trained from scratch.

State the numbers and what they tell you, so your final model has something to be compared against.

**4. Model and method**
- Architecture, for example a pretrained backbone (ResNet, etc.) with two heads: a classification head and a box-regression head.
- Loss: cross-entropy for classes plus L1/Smooth-L1 (and optionally IoU/GIoU loss) for boxes, with the weighting between them. Justify each choice.
- Optimizer, learning rate, scheduler, batch size, epochs, and whether you froze or fine-tuned the backbone.
- Hyperparameters you tuned and how (validation set only).

**5. Results**
- Training curves: train/val loss (total and per component) per epoch.
- Performance metrics progression: val IoU and accuracy per epoch.
- Final test numbers: mean IoU, accuracy, and perhaps the share of predictions with IoU > 0.5.
- Comparison to your baselines.
- Inference plot: a grid of test images with ground truth and predicted boxes, and predicted vs. true class. Include some failures.

**6. Discussion**
- Why did the model succeed or fail? Look at per-class IoU, small or occluded animals, and confusion between cat/dog.
- Over/underfitting, judged from the curves.
- Limitations and what you would try next.

**7. Reproducibility**
- How to run the code, library versions, and random seeds.

# What to commit

```
├── README.md              # the report (or a short summary linking to report/)
├── report/
│   ├── report.md or .pdf
│   └── figures/
│       ├── training_curves.png
│       ├── metrics_progression.png
│       └── inference_plot.png
├── results/
│   ├── baselines.txt
│   └── iou_performance.txt
├── notebooks/ or src/     # your commented working code
├── requirements.txt
└── .gitignore
```

## Things to watch out for

- **Don't commit the dataset** (images, metadata). Add it to `.gitignore` and link to the source or describe how to download it. Also skip large model checkpoints, or use Git LFS if you want to keep them.
- **The submission code PDF is different from your GitHub code.** The PDF must have no comments, no text cells, and no cell outputs. Keep a clean notebook for submission and a documented one for GitHub, or just commit the clean one and put explanations in the README.
- **Check your course's rules on public sharing.** This is a graded, mandatory assignment, and a public repo could be flagged as a fraud or plagiarism risk, especially before the deadline (18 Dec) and the test (5 Jan). I'd make the repo **private** until after the course is fully graded, or ask the teaching staff.
- **Your report is separate from the deliverables.** The deliverables themselves must contain only what's specified, so don't add extra text to the code PDF. Put clear titles, axis labels, and legends in the figures themselves.
- **Sanity-check the notation.** Confirm whether the box coordinates are in 224×224 pixel space after the preprocessing, and state it explicitly.

## Small fixes to your draft

- "have have" → "have"
- "boundary box" → "bounding box" (the standard term)
- "bourdary" → "bounding"
- The example `{'2007_000063.jpg', {...}}` uses set syntax. It should be `{'2007_000063.jpg': {'class': 'dog', 'bbox': [55, 69, 170, 164]}, ...}`.

If you'd like, I can draft the plotting code (training curves, metrics progression, inference grid) or the IoU function and two-headed model next.