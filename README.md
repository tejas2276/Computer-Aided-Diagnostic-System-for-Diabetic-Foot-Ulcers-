# Diabetic foot ulcer image classification

This computer vision study uses **Xception** to extract image features and **XGBoost** to classify them into four DFUC 2021 categories. The notebook also evaluates a neural network classifier and exports predictions for images with missing labels.

[Open the notebook](Footulcer_Predictibility.ipynb) · [View the label table](train.csv) · [Inspect the predictions](test_images_predictions.csv)

## Validation results

The saved XGBoost classification report shows **86% accuracy across 1,191 validation images**. Performance varied by class, and the smallest class had only 50 examples.

| Dataset label | Images | Precision | Recall | F1 score |
| --- | ---: | ---: | ---: | ---: |
| Neither condition | 505 | 0.88 | 0.84 | 0.86 |
| Infection | 512 | 0.84 | 0.88 | 0.86 |
| Ischaemia | 50 | 0.77 | 0.86 | 0.81 |
| Both conditions | 124 | 0.89 | 0.88 | 0.89 |

The classifier identified 86% of the images labelled ischaemia, but only 77% of its predictions for that class matched the labels. The small sample makes those estimates especially sensitive to individual errors.

This is an academic experiment. The scores describe the notebook’s validation split and do not establish clinical performance.

## How the pipeline works

1. Separate the 5,955 fully labelled rows from the 9,949 entries in the CSV. Keep rows with missing labels for prediction.
2. Load images with OpenCV, resize them to 150 × 150 pixels and apply training augmentations such as rotations, flips and shifts.
3. Extract features using Xception in TensorFlow/Keras, then train and tune a multiclass XGBoost classifier.
4. Review class-level metrics and export predicted probabilities and labels for the remaining images.

## Running the notebook

The repository includes the notebook, label table and prediction CSV. The original DFUC 2021 images and trained model files must be supplied or generated separately.

- Obtain the DFUC 2021 training images and open the notebook in Google Colab. A GPU is useful for training.
- Update the Google Drive archive, image, CSV and checkpoint paths to match your environment. If the images are already extracted, skip the archive extraction cells.
- Check the imports for TensorFlow/Keras, XGBoost, OpenCV, scikit-learn, pandas, NumPy and the plotting libraries. Run the training cells before loading saved model files.
