# Decision Tree Classifier (from scratch)

This folder contains an implementation of a **Decision Tree classifier (ID3 style)** written from scratch using NumPy.

## what is implemented
- entropy calculation
- information gain
- recursive tree construction
- categorical feature handling
- prediction by tree traversal

## files
- `decision_tree.py`      : core decision tree implementation

## working principle
The tree is built recursively by:
- computing entropy of labels
- selecting the feature with maximum information gain
- splitting data based on feature values
- stopping when data becomes pure or no features remain

## notes
- designed mainly for categorical data
- implemented for conceptual understanding
- focuses on correctness rather than efficiency

## limitations
- no pruning implemented
- not optimized for large datasets
- continuous features need preprocessing
