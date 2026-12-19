## 1. Problem formulation
- **1.1 Task:** 5-class classification plus one bounding box per image, so two outputs at once: a class (categorical) and 4 box numbers (regression).
- **1.2 Data:** 3179 images at 224×224, metadata.json, box format [xmin, ymin, xmax, ymax] in pixels. Class counts (bird 614, cat 967, cow 154, dog 1096, horse 348) show the data is **imbalanced**. Median box area is 0.417.
- **1.3 Metrics and why:** accuracy and macro-F1 (macro because of the imbalance) for classes. IoU and the share with IoU > 0.5 for boxes. The selection score is val IoU + val macro-F1.

## 2. Data and protocol
- **2.1 Split:** 2225/477/477, stratified, test held out until the end (slide 28).
- **2.2 Preprocessing:** ImageNet normalisation (it must match what ResNet was trained with), boxes scaled to [0,1], any augmentation, and how boxes change with a flip.
- **2.3 Protocol:** tune on validation → fix the settings → 5 runs with new splits (seeds 42–46) → test → mean ± SE. Include the SD vs SE formula.

## 3. Baselines
- **3.1 Dummy baselines:** always-dog (acc .346) and the median box (IoU .468), and why these are the "free" scores.
- **3.2 Untrained model (sanity check):** loss 1.701 vs ln 5 = 1.609, acc .132, IoU .361, and why random heads land at chance level.

## 4. Model and training
- **4.1 Architecture:** frozen ResNet-18 → 7×7×512 features. Include a **figure with shapes**.
  - Class head: avgpool → 512 → 5.
  - Box head: 1×1 conv 512→64 → flatten 3136 → 4 numbers → sigmoid (cx, cy, w, h) → corners.
  - Parameter count: 969,545 trainable.
- **4.2 Why frozen and why hybrid:** pooled features suit "what", spatial features suit "where".
- **4.3 Loss:** CE (on logits) + 5 × L1. Explain what the weight 5 does and doesn't do.
- **4.4 Training:** Adam, lr 1e-3, 30 epochs, dropout 0.5, batch size, best-epoch selection on validation.
- **4.5 Where it is in the code:** cell numbers for the loss, train loop and evaluate. Graders check this.

## 5. Experiments (decision story: evidence → decision)
- **5.1 Learning-rate grid:** 1e-2 to 1e-5, scores, 1e-3 chosen (1.423 vs 1.395).
- **5.2 Head comparison:** pooled vs spatial vs hybrid, and the accuracy vs IoU trade-off.
- **5.3 Regularisation:** dropout and weight decay. Say honestly that 1.469 vs 1.467 is within the noise.
- **5.4 Decision table:** one row per choice, showing the score and what was picked.

## 6. Results
- **6.1 Training curves:** convergence (~epoch 20), validation below training (dropout), and the small box gap.
- **6.2 Test performance:** IoU .659 ± .003, >0.5 80.6%, acc .897, F1 .866, compared to the baselines with the significance argument.
- **6.3 Per class:** IoU and F1 per class, the confusion matrix numbers, cow → horse/dog.
- **6.4 Inference plot:** good cases and failures (cat in a tree → bird, small dogs in clutter), including predicted probabilities.

## 7. Discussion
- **7.1 What it's good and bad at:** large centred animals vs small or occluded ones, birds' small boxes (a hypothesis), cow (few samples).
- **7.2 Limitations:** one shared test set, near-tie selections, no fine-tuning or from-scratch comparison, single box per image.
- **7.3 What you'd try next:** fine-tuning the last block, class weights for cow, better box loss (GIoU).

## 8. Reproducibility
Seeds, Kaggle GPU, library versions, how to run.

## Appendix
Learning-rate grid curves, full tables, and a one-page "numbers to remember".

**Two writing tips**
- Write every number as "value → how it was computed → what it means".
- After each section, add 2–3 likely test questions and answer them in 3 sentences. That turns the report into exam practice.

