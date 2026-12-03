# Error Analysis

Total incorrect test predictions: 23.

Most confused direction: paper -> rock (8 images).

## Displayed examples

- Image: `testpaper03-20.png`; actual: **paper**; predicted: **rock**; confidence: **0.3776**.
- Image: `testpaper01-00.png`; actual: **paper**; predicted: **scissors**; confidence: **0.3818**.
- Image: `testpaper03-23.png`; actual: **paper**; predicted: **scissors**; confidence: **0.3819**.
- Image: `testpaper03-18.png`; actual: **paper**; predicted: **rock**; confidence: **0.4034**.
- Image: `testscissors03-00.png`; actual: **scissors**; predicted: **rock**; confidence: **0.4188**.
- Image: `testpaper03-17.png`; actual: **paper**; predicted: **rock**; confidence: **0.4338**.
- Image: `testpaper01-08.png`; actual: **paper**; predicted: **scissors**; confidence: **0.4764**.
- Image: `testpaper01-10.png`; actual: **paper**; predicted: **scissors**; confidence: **0.4873**.

## Interpretation

The dataset uses CGI hand images on plain white backgrounds. Remaining errors can occur when hand shapes for two gestures look similar after resizing to 64x64 pixels. The small balanced subset also limits variation in hand position, lighting, and background.

## Limitations and future improvements

The model is a small CNN trained from scratch and may not generalize to real photographs. Future work could add more diverse labelled images, stronger but justified augmentation, and a larger CNN while keeping the test set untouched until final evaluation.
