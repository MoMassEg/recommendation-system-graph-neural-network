"""
Heterogeneous Graph Builder for MovieLens Dataset.

Constructs a PyTorch Geometric HeteroData graph with:
- 3 Node Types: 'user', 'movie', 'genre'
- 3 Semantic Edge Types (6 directed message-passing relations):
    1. ('user', 'rates', 'movie') & ('movie', 'rev_rates', 'user')
    2. ('movie', 'belongs_to', 'genre') & ('genre', 'has_movie', 'movie')
    3. ('user', 'prefers', 'genre') & ('genre', 'preferred_by', 'user')

Zero-leakage design: All node statistics, message-passing edges, and user-genre
preference edges are derived strictly from the training split.
"""

import os
import torch
import numpy as np
from torch_geometric.data import HeteroData


def sample_negative_edges(n_users, n_movies, num_samples, forbidden_keys_np, seed=42):
    """Vectorized collision-free negative edge sampling for (user, movie) pairs."""
    rng = np.random.default_rng(seed)
    neg_u_list = []
    neg_m_list = []
    collected = 0

    while collected < num_samples:
        batch_size = int((num_samples - collected) * 1.25) + 1024
        cand_u = rng.integers(0, n_users, size=batch_size, dtype=np.int64)
        cand_m = rng.integers(0, n_movies, size=batch_size, dtype=np.int64)
        cand_keys = cand_u * n_movies + cand_m

        # Filter out any observed positive interactions
        idx = np.searchsorted(forbidden_keys_np, cand_keys)
        valid_mask = (idx == len(forbidden_keys_np)) | (forbidden_keys_np[np.minimum(idx, len(forbidden_keys_np) - 1)] != cand_keys)
        cand_u = cand_u[valid_mask]
        cand_m = cand_m[valid_mask]

        # Deduplicate within sampled batch
        valid_keys = cand_u * n_movies + cand_m
        _, unique_indices = np.unique(valid_keys, return_index=True)
        cand_u = cand_u[unique_indices]
        cand_m = cand_m[unique_indices]

        need = num_samples - collected
        take = min(need, len(cand_u))
        neg_u_list.append(cand_u[:take])
        neg_m_list.append(cand_m[:take])
        collected += take

    neg_u = np.concatenate(neg_u_list)[:num_samples]
    neg_m = np.concatenate(neg_m_list)[:num_samples]
    return torch.tensor(np.stack([neg_u, neg_m], axis=0), dtype=torch.long)


def build_hetero_movielens_graph(base_data_path='movielens_graph_data.pt', output_path='movielens_hetero_data.pt', seed=42):
    if not os.path.exists(base_data_path):
        from data_loader import prepare_movielens_data
        base_data = prepare_movielens_data(random_seed=seed)
        torch.save(base_data, base_data_path)
    else:
        base_data = torch.load(base_data_path, weights_only=False)

    n_users = base_data['n_users']
    n_movies = base_data['n_movies']
    movie_genre_feats = base_data['movie_genre_feats'].numpy()  # (n_movies, n_genres)
    n_genres = movie_genre_feats.shape[1]
    all_genres = base_data['all_genres']

    train_pairs = base_data['train_pairs'].numpy()  # (N_tr, 2)
    train_ratings = base_data['train_ratings'].numpy()
    val_pairs = base_data['val_pairs'].numpy()
    val_ratings = base_data['val_ratings'].numpy()
    test_pairs = base_data['test_pairs'].numpy()
    test_ratings = base_data['test_ratings'].numpy()

    # ------------------------------------------------------------------
    # 1. Node Features (Computed Strictly from Training Split)
    # ------------------------------------------------------------------
    # User features: [norm_log_count, norm_mean_rating, norm_std_rating, 19-dim genre affinity]
    u_counts = np.zeros(n_users, dtype=np.float32)
    u_rating_sum = np.zeros(n_users, dtype=np.float32)
    u_rating_sq_sum = np.zeros(n_users, dtype=np.float32)
    u_genre_counts = np.zeros((n_users, n_genres), dtype=np.float32)
    u_genre_rating_sum = np.zeros((n_users, n_genres), dtype=np.float32)

    for (u, m), r in zip(train_pairs, train_ratings):
        u_counts[u] += 1.0
        u_rating_sum[u] += r
        u_rating_sq_sum[u] += r * r
        m_genres = movie_genre_feats[m]
        u_genre_counts[u] += m_genres
        u_genre_rating_sum[u] += m_genres * r

    u_mean = np.where(u_counts > 0, u_rating_sum / np.maximum(u_counts, 1.0), 3.0)
    u_var = np.where(u_counts > 1, (u_rating_sq_sum / np.maximum(u_counts, 1.0)) - u_mean ** 2, 0.25)
    u_std = np.sqrt(np.maximum(u_var, 0.0))

    norm_u_count = np.log1p(u_counts) / (np.max(np.log1p(u_counts)) + 1e-8)
    norm_u_mean = (u_mean - 0.5) / 4.5
    norm_u_std = np.clip(u_std / 2.0, 0.0, 1.0)
    u_genre_dist = u_genre_counts / (np.sum(u_genre_counts, axis=1, keepdims=True) + 1e-8)

    user_x = np.concatenate(
        [
            norm_u_count[:, None],
            norm_u_mean[:, None],
            norm_u_std[:, None],
            u_genre_dist,
        ],
        axis=1,
    ).astype(np.float32)

    # Movie features: [19-dim multi-hot genres, norm_log_popularity, norm_mean_rating]
    m_counts = np.zeros(n_movies, dtype=np.float32)
    m_rating_sum = np.zeros(n_movies, dtype=np.float32)
    for (u, m), r in zip(train_pairs, train_ratings):
        m_counts[m] += 1.0
        m_rating_sum[m] += r

    m_mean = np.where(m_counts > 0, m_rating_sum / np.maximum(m_counts, 1.0), 3.0)
    norm_m_pop = np.log1p(m_counts) / (np.max(np.log1p(m_counts)) + 1e-8)
    norm_m_mean = (m_mean - 0.5) / 4.5

    movie_x = np.concatenate(
        [
            movie_genre_feats,
            norm_m_pop[:, None],
            norm_m_mean[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    # Genre features: [19-dim identity, norm_movie_freq, norm_genre_mean_rating]
    g_movie_counts = np.sum(movie_genre_feats, axis=0)
    norm_g_freq = g_movie_counts / (np.max(g_movie_counts) + 1e-8)
    g_rating_counts = np.sum(u_genre_counts, axis=0)
    g_rating_totals = np.sum(u_genre_rating_sum, axis=0)
    g_mean = np.where(g_rating_counts > 0, g_rating_totals / np.maximum(g_rating_counts, 1.0), 3.5)
    norm_g_mean = (g_mean - 0.5) / 4.5

    genre_x = np.concatenate(
        [
            np.eye(n_genres, dtype=np.float32),
            norm_g_freq[:, None],
            norm_g_mean[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    # ------------------------------------------------------------------
    # 2. Construct HeteroData Graph Object
    # ------------------------------------------------------------------
    data = HeteroData()

    data['user'].x = torch.tensor(user_x, dtype=torch.float32)
    data['user'].num_nodes = n_users

    data['movie'].x = torch.tensor(movie_x, dtype=torch.float32)
    data['movie'].num_nodes = n_movies

    data['genre'].x = torch.tensor(genre_x, dtype=torch.float32)
    data['genre'].num_nodes = n_genres

    # Edge Type 1: ('user', 'rates', 'movie') and reverse ('movie', 'rev_rates', 'user')
    tr_u = torch.tensor(train_pairs[:, 0], dtype=torch.long)
    tr_m = torch.tensor(train_pairs[:, 1], dtype=torch.long)
    data['user', 'rates', 'movie'].edge_index = torch.stack([tr_u, tr_m], dim=0)
    data['movie', 'rev_rates', 'user'].edge_index = torch.stack([tr_m, tr_u], dim=0)

    # Edge Type 2: ('movie', 'belongs_to', 'genre') and reverse ('genre', 'has_movie', 'movie')
    mg_src, mg_dst = np.nonzero(movie_genre_feats)
    mg_src_t = torch.tensor(mg_src, dtype=torch.long)
    mg_dst_t = torch.tensor(mg_dst, dtype=torch.long)
    data['movie', 'belongs_to', 'genre'].edge_index = torch.stack([mg_src_t, mg_dst_t], dim=0)
    data['genre', 'has_movie', 'movie'].edge_index = torch.stack([mg_dst_t, mg_src_t], dim=0)

    # Edge Type 3: ('user', 'prefers', 'genre') and reverse ('genre', 'preferred_by', 'user')
    # Derived strictly from training set: user rated >= 2 movies in genre with mean >= 3.5
    u_genre_avg = np.where(u_genre_counts > 0, u_genre_rating_sum / np.maximum(u_genre_counts, 1.0), 0.0)
    pref_mask = (u_genre_counts >= 2) & (u_genre_avg >= 3.5)
    ug_src, ug_dst = np.nonzero(pref_mask)
    ug_src_t = torch.tensor(ug_src, dtype=torch.long)
    ug_dst_t = torch.tensor(ug_dst, dtype=torch.long)
    data['user', 'prefers', 'genre'].edge_index = torch.stack([ug_src_t, ug_dst_t], dim=0)
    data['genre', 'preferred_by', 'user'].edge_index = torch.stack([ug_dst_t, ug_src_t], dim=0)

    # ------------------------------------------------------------------
    # 3. Link Prediction Supervision Splits (Pos + Collision-Free Neg)
    # ------------------------------------------------------------------
    all_pairs = np.concatenate([train_pairs, val_pairs, test_pairs], axis=0)
    forbidden_keys = np.sort(np.unique(all_pairs[:, 0].astype(np.int64) * n_movies + all_pairs[:, 1].astype(np.int64)))

    val_pos_edge_index = torch.tensor(val_pairs.T, dtype=torch.long)
    val_neg_edge_index = sample_negative_edges(n_users, n_movies, len(val_pairs), forbidden_keys, seed=seed + 1)

    test_pos_edge_index = torch.tensor(test_pairs.T, dtype=torch.long)
    test_neg_edge_index = sample_negative_edges(n_users, n_movies, len(test_pairs), forbidden_keys, seed=seed + 2)

    payload = {
        'hetero_data': data,
        'n_users': n_users,
        'n_movies': n_movies,
        'n_genres': n_genres,
        'all_genres': all_genres,
        'movie_meta': base_data['movie_meta'],
        'train_pos_edge_index': torch.tensor(train_pairs.T, dtype=torch.long),
        'train_ratings': torch.tensor(train_ratings, dtype=torch.float32),
        'val_pos_edge_index': val_pos_edge_index,
        'val_neg_edge_index': val_neg_edge_index,
        'val_ratings': torch.tensor(val_ratings, dtype=torch.float32),
        'test_pos_edge_index': test_pos_edge_index,
        'test_neg_edge_index': test_neg_edge_index,
        'test_ratings': torch.tensor(test_ratings, dtype=torch.float32),
        'forbidden_keys': forbidden_keys,
    }

    print("=== Heterogeneous Graph Summary ===")
    print(data)
    print(f"Node types: {data.node_types}")
    print(f"Edge types ({len(data.edge_types)}): {data.edge_types}")
    print(
        f"Link Prediction Splits -> Train Pos: {len(train_pairs)}, "
        f"Val Pos/Neg: {len(val_pairs)}/{val_neg_edge_index.shape[1]}, "
        f"Test Pos/Neg: {len(test_pairs)}/{test_neg_edge_index.shape[1]}"
    )

    torch.save(payload, output_path)
    print(f"Saved '{output_path}'.")
    return payload


if __name__ == '__main__':
    build_hetero_movielens_graph()
