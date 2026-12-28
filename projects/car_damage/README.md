# Car Damage Detection

**Problem:** Classify generated vehicle-panel illustrations into undamaged, scratch, dent or crack categories.

This project demonstrates convolutional neural network architecture, training, optimization and image classification using NumPy. Data is **procedurally generated**, not car photographs. It learns patterns specific to the simulation and is not an operational damage inspection model.

## Architecture

```text
32×32 RGB → 3×3 conv (8 filters) → ReLU → average pool
          → 3×3 conv (12 filters) → ReLU → average pool
          → flatten → dense (48) → ReLU → dense (4) → softmax
```

Implemented using NumPy: convolution, backpropagation, L2 regularization, cross-entropy loss, Adam, validation checkpoint selection and finite-difference gradient tests. Pillow generates independently seeded images with random panel colours, reflections, seams, orientations and defect characteristics. No transfer learning is claimed in this version.

**Measured:** 800 training, 180 validation and 240 independent synthetic test images. Test accuracy 95.8%, macro F1 0.959. Majority baseline 25%.

![Actual learning curves and confusion matrix](../../reports/car_damage/evaluation.png)

![Synthetic panel examples](../../reports/car_damage/examples.png)

```bash
python -m projects.car_damage.train
python -m projects.car_damage.train --image reports/car_damage/sample_scratch.png
```

Try the synthetic sample or upload an image to the local playground. Even if the model returns a high score, it has not been validated on real vehicle photographs. To improve it for real-world use, obtain a properly licensed labelled dataset, split by vehicle/source, train a transfer-learning baseline in PyTorch, and evaluate on an independent photographic test set.
