# RPS Vision Lab demo

Run `python web/app.py` from the project root; visit http://127.0.0.1:5000.

The app shares build_model and PREPROCESS with tools/rps_pipeline.py, uses checkpoint class mapping/architecture metadata, and requires the model hash to match both selection_lock.json and test_metrics.json. Current results are read from CSV, not hardcoded. Precision/recall/F1 tables contain only the three actual classes. Predictions return uncalibrated softmax scores. The page explicitly reports Scissors failure and prior test exposure. This is an experimental academic demo with no verified real-photo reliability. Sample images are illustrative dataset inputs, not independent performance evidence. Upload limit is 8 MB.
