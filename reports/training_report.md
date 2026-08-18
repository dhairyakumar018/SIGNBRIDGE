# SignBridge AI — Automated Training & Evaluation Report

- **Language**: `ISL`
- **Model Type**: `bilstm`
- **Number of Sign Classes**: `3`
- **Test Set Size**: `9 sequences`

## Overall Test Performance Metrics

| Metric | Measured Score |
|--------|----------------|
| **Test Accuracy** | **33.33%** |
| **Precision** | 11.11% |
| **Recall** | 33.33% |
| **F1 Score** | 16.67% |
| **Top-3 Accuracy** | 100.00% |
| **Latency per Sample** | 169.95 ms |

## Per-Class Accuracy

| Sign Class | Accuracy |
|------------|----------|
| `HELLO` | 100.00% |
| `THANK_YOU` | 0.00% |
| `YES` | 0.00% |

## Training Artifacts Generated

- `reports/accuracy.png` — Training & Validation Accuracy Curves
- `reports/loss.png` — Training & Validation Loss Curves
- `reports/confusion_matrix.png` — Confusion Matrix Heatmap
- `reports/metrics.json` — Evaluated Metrics JSON
- `models/best_model.keras` — Trained Keras Model
- `models/labels.json` — Class Label Registry
- `models/preprocessing.json` — Preprocessing Configurations
- `models/model_metadata.json` — Real-Time Inference Metadata