"""
Inference helper functions for loading homogeneous (GCN, GraphSAGE, GAT)
and heterogeneous (HeteroMovieGNN) models and generating recommendations.
"""

import os
import torch
import numpy as np
from models import GCNRecommender, GraphSAGERecommender, GATRecommender
from hetero_model import HeteroMovieGNN


class MovieRecommenderSystem:
    def __init__(
        self,
        data_path='movielens_graph_data.pt',
        hetero_data_path='movielens_hetero_data.pt',
        checkpoint_dir='checkpoints',
    ):
        self.data = torch.load(data_path, weights_only=False)
        self.n_users = self.data['n_users']
        self.n_movies = self.data['n_movies']
        self.genre_dim = self.data['movie_genre_feats'].shape[1]
        self.edge_index = self.data['edge_index']
        self.movie_genre_feats = self.data['movie_genre_feats']
        self.movie_meta = self.data['movie_meta']
        self.all_genres = self.data.get('all_genres', [])

        # Load homogeneous models (GCN, GraphSAGE, GAT)
        self.models = {
            'GCN': GCNRecommender(self.n_users, self.n_movies, self.genre_dim),
            'GraphSAGE': GraphSAGERecommender(self.n_users, self.n_movies, self.genre_dim),
            'GAT': GATRecommender(self.n_users, self.n_movies, self.genre_dim, heads=4),
        }

        for name, model in self.models.items():
            ckpt_path = os.path.join(checkpoint_dir, f"{name.lower()}_best.pt")
            if os.path.exists(ckpt_path):
                weights = torch.load(ckpt_path, weights_only=False)
                model.load_state_dict(weights)
            model.eval()

        # Build user history lookup from all splits
        self.user_history = {}
        all_pairs = torch.cat(
            [self.data['train_pairs'], self.data['val_pairs'], self.data['test_pairs']], dim=0
        ).numpy()
        all_ratings = torch.cat(
            [self.data['train_ratings'], self.data['val_ratings'], self.data['test_ratings']], dim=0
        ).numpy()

        for (u, m), r in zip(all_pairs, all_ratings):
            if u not in self.user_history:
                self.user_history[u] = []
            self.user_history[u].append((m, r))

        # Precompute node embeddings for homogeneous models
        self.embeddings = {}
        with torch.no_grad():
            for name, model in self.models.items():
                h_u, h_m = model(self.edge_index, self.movie_genre_feats)
                self.embeddings[name] = (h_u, h_m)

        # Load Heterogeneous GNN if available
        self.hetero_model = None
        self.hetero_z_dict = None
        self.hetero_data = None
        hetero_ckpt = os.path.join(checkpoint_dir, 'hetero_gnn_best.pt')
        if os.path.exists(hetero_data_path) and os.path.exists(hetero_ckpt):
            h_payload = torch.load(hetero_data_path, weights_only=False)
            self.hetero_data = h_payload['hetero_data']
            node_feature_dims = {
                ntype: self.hetero_data[ntype].x.shape[1] for ntype in self.hetero_data.node_types
            }
            num_nodes_dict = {
                ntype: self.hetero_data[ntype].num_nodes for ntype in self.hetero_data.node_types
            }
            self.hetero_model = HeteroMovieGNN(
                node_feature_dims=node_feature_dims,
                num_nodes_dict=num_nodes_dict,
                hidden_dim=64,
            )
            self.hetero_model.load_state_dict(torch.load(hetero_ckpt, weights_only=False))
            self.hetero_model.eval()
            with torch.no_grad():
                self.hetero_z_dict = self.hetero_model.encode(
                    self.hetero_data.x_dict, self.hetero_data.edge_index_dict
                )
                self.embeddings['HeteroGNN'] = (
                    self.hetero_z_dict['user'],
                    self.hetero_z_dict['movie'],
                )

    def get_user_history(self, u_idx):
        if u_idx not in self.user_history:
            return []
        items = sorted(self.user_history[u_idx], key=lambda x: x[1], reverse=True)
        history = []
        for m_idx, rating in items:
            meta = self.movie_meta.get(m_idx, {})
            history.append(
                {
                    'movie_idx': m_idx,
                    'title': meta.get('title', f"Movie {m_idx}"),
                    'genres': meta.get('genres', []),
                    'poster': meta.get('poster', ''),
                    'rating': float(rating),
                }
            )
        return history

    def recommend_for_user(self, u_idx, model_name='GraphSAGE', top_k=10, exclude_rated=True):
        if model_name == 'HeteroGNN' and self.hetero_model is not None:
            h_u, h_m = self.embeddings['HeteroGNN']
            user_emb = h_u[u_idx : u_idx + 1].expand(self.n_movies, -1)
            with torch.no_grad():
                probs = self.hetero_model.predict_probs(user_emb, h_m).numpy()
            scores = probs * 4.5 + 0.5
            is_prob = True
        else:
            if model_name not in self.models:
                model_name = 'GraphSAGE'
            model = self.models[model_name]
            h_u, h_m = self.embeddings[model_name]
            user_emb = h_u[u_idx : u_idx + 1].expand(self.n_movies, -1)
            with torch.no_grad():
                scores = model.predict_rating(user_emb, h_m).numpy()
            probs = None
            is_prob = False

        rated_movies = set()
        if exclude_rated and u_idx in self.user_history:
            rated_movies = set(m for m, _ in self.user_history[u_idx])

        ranked_indices = np.argsort(scores)[::-1]
        recommendations = []
        for m_idx in ranked_indices:
            if m_idx in rated_movies:
                continue
            meta = self.movie_meta.get(int(m_idx), {})
            entry = {
                'movie_idx': int(m_idx),
                'title': meta.get('title', f"Movie {m_idx}"),
                'genres': meta.get('genres', []),
                'poster': meta.get('poster', ''),
                'predicted_rating': float(scores[m_idx]),
            }
            if is_prob:
                entry['link_probability'] = float(probs[m_idx])
            recommendations.append(entry)
            if len(recommendations) >= top_k:
                break

        return recommendations

    def get_similar_movies(self, target_movie_idx, model_name='GraphSAGE', top_k=5):
        if model_name not in self.embeddings:
            model_name = 'GraphSAGE'
        _, h_m = self.embeddings[model_name]
        m_vec = h_m[target_movie_idx : target_movie_idx + 1]

        norm_m = torch.norm(m_vec, dim=-1, keepdim=True)
        norm_all = torch.norm(h_m, dim=-1, keepdim=True)
        cos_sim = (torch.mm(m_vec, h_m.t()) / (norm_m * norm_all.t() + 1e-8)).squeeze(0).numpy()

        similar_indices = np.argsort(cos_sim)[::-1]
        results = []
        for idx in similar_indices:
            if idx == target_movie_idx:
                continue
            meta = self.movie_meta.get(int(idx), {})
            results.append(
                {
                    'movie_idx': int(idx),
                    'title': meta.get('title', f"Movie {idx}"),
                    'genres': meta.get('genres', []),
                    'poster': meta.get('poster', ''),
                    'similarity': float(cos_sim[idx]),
                }
            )
            if len(results) >= top_k:
                break
        return results

    def get_user_genre_preferences_from_hetero(self, u_idx, top_k=6):
        """Compute latent cosine affinity between a user node and genre nodes in HeteroGNN."""
        if self.hetero_z_dict is None:
            return []
        u_vec = self.hetero_z_dict['user'][u_idx : u_idx + 1]
        g_vecs = self.hetero_z_dict['genre']
        norm_u = torch.norm(u_vec, dim=-1, keepdim=True)
        norm_g = torch.norm(g_vecs, dim=-1, keepdim=True)
        cos_sim = (torch.mm(u_vec, g_vecs.t()) / (norm_u * norm_g.t() + 1e-8)).squeeze(0).numpy()
        top_idx = np.argsort(cos_sim)[::-1][:top_k]
        return [
            {'genre': self.all_genres[i], 'affinity': float(cos_sim[i])}
            for i in top_idx
            if i < len(self.all_genres)
        ]


if __name__ == '__main__':
    rec = MovieRecommenderSystem()
    print("Testing recommendations for User 0 using GraphSAGE:")
    recs = rec.recommend_for_user(0, model_name='GraphSAGE', top_k=5)
    for r in recs:
        print(f"  {r['title']} | Score: {r['predicted_rating']:.2f} | Genres: {', '.join(r['genres'])}")
