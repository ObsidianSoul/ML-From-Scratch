# K-Means Clustering (from scratch)

This folder contains an implementation of the **K-Means clustering algorithm** written from scratch using NumPy.

## what is implemented
- random centroid initialization
- euclidean distance based assignment
- centroid update using mean of cluster points
- convergence check
- inertia (within-cluster sum of squares)
- elbow method visualization

## files
- `kmeans.py`        : core k-means implementation

## working principle
1. randomly initialize k centroids
2. assign each data point to the nearest centroid
3. update centroids as the mean of assigned points
4. repeat until centroids stop changing

## notes
- implemented step-by-step for clarity
- no sklearn or external clustering libraries used
- suitable for low to medium dimensional data

## limitations
- random initialization may lead to local minima
- requires manual selection of k
- sensitive to feature scaling
