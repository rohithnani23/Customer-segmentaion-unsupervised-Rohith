from sklearn.metrics import silhouette_score, davies_bouldin_score

def evaluate_clustering(data, labels):
    if len(set(labels)) > 1:
        sil = silhouette_score(data, labels)
        db = davies_bouldin_score(data, labels)
        return sil, db
    return None, None