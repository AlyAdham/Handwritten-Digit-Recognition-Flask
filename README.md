# Handwritten digit recognition

A Flask app where you draw a digit and a PyTorch CNN predicts what it is.

This builds on Prajwal Shegaonkar's [Handwritten Digit Recognition Flask app](https://github.com/Prajwal10031999/Handwritten-Digit-Recognition-CNN-Flask-App-), which provided the original model and web page.

## What I added

- A page showing what the network's layers respond to (`/cnn_mlp_viz`)
- A page with the confusion matrix and per-digit scores (`/metrics`)

## Results

99% accuracy on 12,000 held-out images. The most common mistake is reading a 9 as a 4. Full results are in `checkpoint/performance_metrics.txt`.

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.
