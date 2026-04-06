import numpy as np
import structlog
from sklearn.cluster import DBSCAN

from malcolm.storage.db import MalcolmDB

log = structlog.get_logger()


def cluster_faces(db: MalcolmDB, eps: float = 0.6, min_samples: int = 3) -> dict[int, list[str]]:
    """Cluster all unlabeled face embeddings using DBSCAN.

    Args:
        eps: Maximum distance between two samples in a cluster.
             Lower = stricter (fewer faces per cluster). 0.6 works well for ArcFace.
        min_samples: Minimum faces to form a cluster (filters out one-off detections).

    Returns:
        {cluster_id: [face_ids]} — cluster_id -1 is noise/unclustered.
    """
    faces_df = db.faces.to_pandas()

    # Only cluster unlabeled faces
    unlabeled = faces_df[faces_df["character_label"] == ""]
    if unlabeled.empty:
        log.info("no_unlabeled_faces")
        return {}

    face_ids = unlabeled["face_id"].tolist()
    vectors = np.stack(unlabeled["vector"].values)

    log.info("clustering_faces", count=len(face_ids), eps=eps, min_samples=min_samples)

    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit(vectors)
    labels = clustering.labels_

    clusters: dict[int, list[str]] = {}
    for face_id, label in zip(face_ids, labels):
        clusters.setdefault(int(label), []).append(face_id)

    n_clusters = len([k for k in clusters if k != -1])
    n_noise = len(clusters.get(-1, []))
    log.info("clustering_complete", clusters=n_clusters, noise_faces=n_noise)

    return clusters


def get_cluster_representatives(db: MalcolmDB, clusters: dict[int, list[str]],
                                max_samples: int = 8) -> list[dict]:
    """For each cluster, pick representative faces spread across the cluster.

    Returns list of dicts with `samples` (list of face_ids sorted by similarity
    to centroid) so the UI can show multiple examples.
    """
    faces_df = db.faces.to_pandas()
    face_lookup = {row["face_id"]: row for _, row in faces_df.iterrows()}

    representatives = []
    for cluster_id, face_ids in sorted(clusters.items()):
        if cluster_id == -1:
            continue

        cluster_faces = [face_lookup[fid] for fid in face_ids if fid in face_lookup]
        if not cluster_faces:
            continue

        vectors = np.stack([f["vector"] for f in cluster_faces])
        centroid = vectors.mean(axis=0)
        centroid = centroid / np.linalg.norm(centroid)

        # Rank all faces by similarity to centroid
        similarities = vectors @ centroid
        sorted_indices = np.argsort(-similarities)  # descending

        # Pick up to max_samples, spread across the ranking
        n = min(max_samples, len(sorted_indices))
        if len(sorted_indices) <= max_samples:
            sample_indices = sorted_indices.tolist()
        else:
            # Take the best one, then evenly space the rest
            step = len(sorted_indices) / n
            sample_indices = [int(i * step) for i in range(n)]
            # Always include the best
            if 0 not in sample_indices:
                sample_indices[0] = 0
            sample_indices = [sorted_indices[i] for i in sample_indices]

        best_face = cluster_faces[sorted_indices[0]]
        sample_face_ids = [cluster_faces[i]["face_id"] for i in sample_indices]

        representatives.append({
            "cluster_id": cluster_id,
            "face_id": best_face["face_id"],  # primary representative
            "samples": sample_face_ids,        # multiple examples
            "episode_id": best_face["episode_id"],
            "frame_id": best_face["frame_id"],
            "timestamp_sec": best_face["timestamp_sec"],
            "bbox": [best_face["bbox_x1"], best_face["bbox_y1"],
                     best_face["bbox_x2"], best_face["bbox_y2"]],
            "count": len(face_ids),
        })

    representatives.sort(key=lambda x: x["count"], reverse=True)
    return representatives


def assign_label(db: MalcolmDB, clusters: dict[int, list[str]],
                 cluster_id: int, label: str):
    """Assign a character label to all faces in a cluster.

    This updates the faces table in LanceDB.
    """
    face_ids = clusters.get(cluster_id, [])
    if not face_ids:
        return

    faces_df = db.faces.to_pandas()

    # Update labels
    mask = faces_df["face_id"].isin(face_ids)
    faces_df.loc[mask, "character_label"] = label

    # Overwrite the faces table
    db.db.drop_table("faces")
    db.db.create_table("faces", data=faces_df)

    log.info("assigned_label", cluster_id=cluster_id, label=label, faces=len(face_ids))


def split_cluster(db: MalcolmDB, clusters: dict[int, list[str]],
                  cluster_id: int, eps: float = 0.4,
                  min_samples: int = 2) -> dict[int, list[str]]:
    """Re-cluster a single cluster with tighter parameters, splitting it into sub-clusters.

    Updates the clusters dict in-place and returns the new sub-clusters.
    """
    face_ids = clusters.get(cluster_id, [])
    if not face_ids:
        return {}

    faces_df = db.faces.to_pandas()
    face_lookup = {row["face_id"]: row for _, row in faces_df.iterrows()}

    cluster_faces = [face_lookup[fid] for fid in face_ids if fid in face_lookup]
    if len(cluster_faces) < 2:
        return {}

    vectors = np.stack([f["vector"] for f in cluster_faces])

    sub_clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit(vectors)
    sub_labels = sub_clustering.labels_

    n_sub = len(set(sub_labels) - {-1})
    if n_sub <= 1:
        log.info("split_no_effect", cluster_id=cluster_id,
                 hint=f"try lower eps (current: {eps})")
        return {}

    # Remove old cluster
    del clusters[cluster_id]

    # Find max existing cluster ID to avoid collisions
    max_id = max(clusters.keys()) if clusters else -1

    new_clusters: dict[int, list[str]] = {}
    for face_id, sub_label in zip(face_ids, sub_labels):
        if sub_label == -1:
            clusters.setdefault(-1, []).append(face_id)  # noise
        else:
            new_id = max_id + 1 + sub_label
            new_clusters.setdefault(new_id, []).append(face_id)

    clusters.update(new_clusters)

    log.info("split_cluster", original=cluster_id, new_clusters=len(new_clusters),
             noise=sum(1 for l in sub_labels if l == -1))
    return new_clusters
