import pickle
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize

EMBEDDINGS_FILE = "image_embeddings.pkl"

def group_photos(embeddings, timestamps=None, eps=None, min_samples=2):
    """
    Group images into stories using DBSCAN clustering on CLIP embeddings.
    Automatically adjusts eps based on average cosine distance if eps is not provided.
    Optionally separates photos taken at different times using timestamps.
    
    Args:
        embeddings (dict): {filename: vector}
        timestamps (dict, optional): {filename: timestamp}
        eps (float, optional): DBSCAN distance threshold
        min_samples (int): min photos per cluster
    
    Returns:
        dict: {cluster_id: [filenames]}
    """
    filenames = list(embeddings.keys())
    X = np.vstack(list(embeddings.values()))
    X = normalize(X)  # normalize for cosine similarity

    # Compute cosine distance matrix
    cosine_sim = np.dot(X, X.T)
    cosine_dist = 1 - cosine_sim
    # Average off-diagonal distance
    n = len(filenames)
    if eps is None:
        avg_dist = np.sum(cosine_dist) / (n*n - n) if n > 1 else 0.5
        # Set eps a bit smaller than average distance to avoid all in one cluster
        eps = max(0.1, avg_dist * 0.8)

    # If timestamps provided, split embeddings by time clusters
    if timestamps:
        # Group filenames by approximate time clusters (e.g. by day)
        from collections import defaultdict
        time_groups = defaultdict(list)
        for fname in filenames:
            # Convert timestamp to date string for grouping
            ts = timestamps.get(fname)
            if ts is None:
                time_groups["unknown"].append(fname)
            else:
                # Assuming timestamp is a datetime or string parseable to date
                if hasattr(ts, 'date'):
                    date_key = ts.date()
                else:
                    import dateutil.parser
                    date_key = dateutil.parser.parse(ts).date()
                time_groups[date_key].append(fname)

        clusters = {}
        cluster_id = 0
        for group_fnames in time_groups.values():
            group_indices = [filenames.index(f) for f in group_fnames]
            group_X = X[group_indices]
            clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
            labels = clustering.fit_predict(group_X)
            for label, idx in zip(labels, group_indices):
                if label == -1:
                    # Noise points get their own cluster with negative label
                    clusters[cluster_id] = [filenames[idx]]
                    cluster_id += 1
                else:
                    key = cluster_id + label
                    if key not in clusters:
                        clusters[key] = []
                    clusters[key].append(filenames[idx])
            cluster_id += max(labels)+1 if len(labels) > 0 else 0

        return clusters

    else:
        clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        labels = clustering.fit_predict(X)

        clusters = {}
        for label, fname in zip(labels, filenames):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(fname)

        return clusters

# Test run
if __name__ == "__main__":
    with open(EMBEDDINGS_FILE, "rb") as f:
        embs = pickle.load(f)

    stories = group_photos(embs, eps=0.3, min_samples=1)
    for cluster_id, photos in stories.items():
        print(f"Story {cluster_id}: {photos}")