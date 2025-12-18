# Logistic Regression (from scratch)

This folder contains an implementation of **Logistic Regression from scratch** using NumPy.
The model is implemented without using any machine learning libraries.

## what is implemented
- binary logistic regression
- sigmoid activation
- binary cross-entropy loss
- gradient descent optimization
- bias term handled separately
- fully vectorized operations

## files
- `Logistic_Regression.py` : core implementation of logistic regression

## working principle
The model learns parameters by minimizing binary cross-entropy loss using gradient descent.
Predictions are obtained by applying a sigmoid function and thresholding at 0.5.

## notes
- feature scaling is required before training
- designed for binary classification problems
- implemented for learning purposes

## limitations
- supports only binary classification
- no regularization added
- not optimized for very large datasets
