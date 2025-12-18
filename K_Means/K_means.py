import numpy as np


def euc_dist(point, centers):
    """
    point=shape (n,)
    centers=shape (k, n)
    returns=distances of point from each center (k,)
    """
    return np.sqrt(np.sum((centers - point) ** 2, axis=1))


def init_centroids(x, k):
    """
    x=(m, n)
    k=number of clusters
    """
    rand_indices = np.random.choice(x.shape[0], k, replace=False)
    centroids = x[rand_indices]
    return centroids


def assign_clusters(x, centroids):
    """
    this func assigns each point to its nearest centroid
    """
    clusters = [[] for _ in range(len(centroids))]

    for i in range(x.shape[0]):
        distances = euc_dist(x[i], centroids)
        nearest_center = np.argmin(distances)
        clusters[nearest_center].append(x[i])

    return clusters


def update_centroids(clusters, old_centroids):
    """
    Updation of centroids using mean of the cluster points
    """
    new_centroids = np.zeros_like(old_centroids)

    for i in range(len(clusters)):
        if len(clusters[i]) == 0:
            # if no points assigned, keep old centroid
            new_centroids[i] = old_centroids[i]
        else:
            new_centroids[i] = np.mean(clusters[i], axis=0)

    return new_centroids


def kmeans(x, k, max_iters=100):
    """
    actual k means func
    """
    x = np.array(x)
    centroids = init_centroids(x, k)

    for iteration in range(max_iters):
        clusters = assign_clusters(x, centroids)
        new_centroids = update_centroids(clusters, centroids)

        if np.allclose(centroids, new_centroids, atol=1e-4):
            break

        centroids = new_centroids

    return centroids, clusters


def compute_inertia(centroids, clusters):
    """
    total within cluster sum of squares
    """
    inertia = 0
    for i in range(len(clusters)):
        cluster_pts = np.array(clusters[i])
        if len(cluster_pts) == 0:
            continue
        inertia += np.sum((cluster_pts - centroids[i]) ** 2)

    return inertia
