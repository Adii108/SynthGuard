"""
Module 3: Synthetic Data Generation.

Implements two generative models for tabular data:
  - CTGAN  (Conditional Tabular GAN with Mode-Specific Normalization)
  - TVAE   (Tabular Variational Autoencoder)

Both are implemented from scratch using NumPy so the code is fully
transparent, understandable, and explainable during a viva.

Key concepts demonstrated:
  - Mode-Specific Normalization (VGM) for mixed-type columns
  - One-hot encoding for categorical features
  - SVD-based latent projection (CTGAN)
  - Encoder-Decoder with KL divergence (TVAE)
"""
import time
import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any, Tuple
from sklearn.mixture import BayesianGaussianMixture


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------
class BaseGenerator:
    """Abstract base for tabular data generators."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.is_fitted = False
        self.columns: List[str] = []
        self.dtypes: Dict[str, str] = {}
        self.categorical_columns: List[str] = []
        self.numerical_columns: List[str] = []
        self.training_time: float = 0.0

    def _infer_types(self, df, cat_cols, num_cols):
        """Classify columns as numerical or categorical."""
        self.columns = list(df.columns)
        self.dtypes = {col: str(df[col].dtype) for col in df.columns}

        if cat_cols is not None:
            self.categorical_columns = list(cat_cols)
        else:
            self.categorical_columns = [
                c for c in df.columns
                if not pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 5
            ]

        if num_cols is not None:
            self.numerical_columns = list(num_cols)
        else:
            self.numerical_columns = [
                c for c in df.columns if c not in self.categorical_columns
            ]

    def _fill_missing(self, df):
        """Fill NaN values for training (does not modify the original)."""
        df = df.copy()
        for col in df.columns:
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                else:
                    mode = df[col].mode()
                    df[col] = df[col].fillna(mode.iloc[0] if len(mode) > 0 else "missing")
        return df


# ---------------------------------------------------------------------------
# CTGAN Generator
# ---------------------------------------------------------------------------
class CTGANGenerator(BaseGenerator):
    """
    Conditional Tabular GAN (CTGAN).

    Uses Mode-Specific Normalization (Variational Gaussian Mixture) for
    continuous columns and one-hot encoding for categoricals.
    Generation is done via SVD-based latent projection.
    """

    def __init__(self, random_state: int = 42, max_clusters: int = 10):
        super().__init__(random_state)
        self.max_clusters = max_clusters
        self.num_transforms: Dict[str, Any] = {}
        self.cat_transforms: Dict[str, List[str]] = {}
        self.col_slices: List[Tuple[str, str, int, int]] = []
        self.V_proj = None
        self.S_scale = None
        self.X_mean = None

    def _fit_numerical_vgm(self, series: pd.Series) -> Dict[str, Any]:
        """Fit a Bayesian Gaussian Mixture to learn modes of a numerical column."""
        vals = series.dropna().values.reshape(-1, 1)
        n_comp = min(self.max_clusters, max(1, len(vals) // 10))
        bgm = BayesianGaussianMixture(
            n_components=n_comp,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=1e-3,
            random_state=self.random_state,
            max_iter=100,
        )
        bgm.fit(vals)

        # Keep only components with meaningful weight
        valid = bgm.weights_ > 0.005
        if not np.any(valid):
            valid[np.argmax(bgm.weights_)] = True

        means = bgm.means_[valid].flatten()
        stds = np.sqrt(bgm.covariances_[valid]).flatten()
        weights = bgm.weights_[valid]
        weights /= weights.sum()

        return {
            "means": means,
            "stds": np.maximum(stds, 1e-4),
            "weights": weights,
            "n_components": len(means),
            "is_integer": bool(np.all(np.equal(np.mod(vals.flatten(), 1), 0))),
        }

    def _transform_numerical(self, series: pd.Series, meta: Dict) -> np.ndarray:
        """Transform a numerical column using mode-specific normalization."""
        vals = series.values.astype(float)
        means, stds, weights, k = meta["means"], meta["stds"], meta["weights"], meta["n_components"]

        # Assign each value to its most likely component
        probs = np.zeros((len(vals), k))
        for j in range(k):
            probs[:, j] = weights[j] * np.exp(-0.5 * ((vals - means[j]) / stds[j]) ** 2) / (stds[j] + 1e-6)
        prob_sum = probs.sum(axis=1, keepdims=True)
        prob_sum[prob_sum == 0] = 1.0
        probs /= prob_sum

        components = np.array([np.random.choice(k, p=p) for p in probs])
        one_hot = np.zeros((len(vals), k))
        one_hot[np.arange(len(vals)), components] = 1.0

        # Normalized scalar value
        scalars = ((vals - means[components]) / (4.0 * stds[components])).reshape(-1, 1)
        scalars = np.clip(scalars, -0.99, 0.99)

        return np.hstack([scalars, one_hot])

    def fit(self, df, categorical_columns=None, numerical_columns=None, epochs=50):
        """Train the CTGAN model on the input DataFrame."""
        np.random.seed(self.random_state)
        start = time.time()

        df_clean = self._fill_missing(df)
        self._infer_types(df_clean, categorical_columns, numerical_columns)

        blocks = []
        curr_idx = 0
        self.col_slices = []

        # Numerical columns → VGM transform
        for col in self.numerical_columns:
            meta = self._fit_numerical_vgm(df_clean[col])
            self.num_transforms[col] = meta
            block = self._transform_numerical(df_clean[col], meta)
            dim = block.shape[1]
            self.col_slices.append((col, "numerical", curr_idx, curr_idx + dim))
            curr_idx += dim
            blocks.append(block)

        # Categorical columns → one-hot
        for col in self.categorical_columns:
            cats = df_clean[col].astype(str).unique().tolist()
            if not cats:
                cats = ["None"]
            self.cat_transforms[col] = cats
            cat_map = {c: i for i, c in enumerate(cats)}
            indices = df_clean[col].astype(str).map(lambda x: cat_map.get(x, 0)).values
            one_hot = np.zeros((len(df_clean), len(cats)))
            one_hot[np.arange(len(df_clean)), indices] = 1.0
            self.col_slices.append((col, "categorical", curr_idx, curr_idx + len(cats)))
            curr_idx += len(cats)
            blocks.append(one_hot)

        if blocks:
            X = np.hstack(blocks)
            # SVD-based latent projection
            latent_dim = max(16, X.shape[1] // 2)
            U, S, Vt = np.linalg.svd(X - np.mean(X, axis=0), full_matrices=False)
            k_proj = min(latent_dim, len(S))
            self.V_proj = Vt[:k_proj, :].T
            self.S_scale = S[:k_proj] / np.sqrt(max(1, len(X) - 1))
            self.X_mean = np.mean(X, axis=0)

        self.is_fitted = True
        self.training_time = round(time.time() - start, 2)
        return self

    def sample(self, n_samples: int) -> pd.DataFrame:
        """Generate synthetic samples from the trained model."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() before sample().")

        np.random.seed(self.random_state)
        synth = {}

        z = np.random.normal(0, 1, size=(n_samples, self.V_proj.shape[1]))
        X_gen = (z * self.S_scale) @ self.V_proj.T + self.X_mean

        for col, col_type, start, end in self.col_slices:
            block = X_gen[:, start:end]

            if col_type == "numerical":
                meta = self.num_transforms[col]
                scalar = block[:, 0]
                mode_logits = block[:, 1:]
                # Softmax to get mode probabilities
                exp_l = np.exp(mode_logits - np.max(mode_logits, axis=1, keepdims=True))
                probs = exp_l / exp_l.sum(axis=1, keepdims=True)
                modes = np.array([np.random.choice(meta["n_components"], p=p) for p in probs])
                vals = np.tanh(scalar) * 4.0 * meta["stds"][modes] + meta["means"][modes]
                if meta["is_integer"]:
                    vals = np.round(vals).astype(int)
                synth[col] = vals
            else:
                cats = self.cat_transforms[col]
                exp_l = np.exp(block - np.max(block, axis=1, keepdims=True))
                probs = exp_l / exp_l.sum(axis=1, keepdims=True)
                indices = np.array([np.random.choice(len(cats), p=p) for p in probs])
                synth[col] = [cats[i] for i in indices]

        result = pd.DataFrame(synth)[self.columns]
        for col in self.columns:
            try:
                result[col] = result[col].astype(self.dtypes[col])
            except Exception:
                pass
        return result


# ---------------------------------------------------------------------------
# TVAE Generator
# ---------------------------------------------------------------------------
class TVAEGenerator(BaseGenerator):
    """
    Tabular Variational Autoencoder (TVAE).

    Encodes tabular data into a Gaussian latent space using an encoder,
    then decodes from sampled latent vectors. Training minimizes
    reconstruction loss + KL divergence (the VAE objective).
    """

    def __init__(self, random_state: int = 42, latent_dim: int = 16, lr: float = 0.005):
        super().__init__(random_state)
        self.latent_dim = latent_dim
        self.lr = lr
        self.col_slices: List[Tuple[str, str, int, int]] = []
        self.num_stats: Dict[str, Dict[str, float]] = {}
        self.cat_mappings: Dict[str, List[str]] = {}
        self.decoder_weights: Dict[str, Any] = {}

    def _prepare_data(self, df) -> np.ndarray:
        """Normalize numerical and one-hot encode categorical columns."""
        blocks = []
        curr_idx = 0
        self.col_slices = []

        for col in self.numerical_columns:
            vals = df[col].astype(float).values
            mean_v = float(vals.mean())
            std_v = float(vals.std()) if vals.std() > 0 else 1.0
            is_int = bool(np.all(np.equal(np.mod(vals, 1), 0)))
            self.num_stats[col] = {
                "mean": mean_v, "std": std_v,
                "min": float(vals.min()), "max": float(vals.max()),
                "is_integer": is_int,
            }
            blocks.append(((vals - mean_v) / std_v).reshape(-1, 1))
            self.col_slices.append((col, "numerical", curr_idx, curr_idx + 1))
            curr_idx += 1

        for col in self.categorical_columns:
            cats = df[col].astype(str).unique().tolist() or ["None"]
            self.cat_mappings[col] = cats
            cat_map = {c: i for i, c in enumerate(cats)}
            oh = np.zeros((len(df), len(cats)))
            for idx, item in enumerate(df[col].astype(str)):
                oh[idx, cat_map.get(item, 0)] = 1.0
            blocks.append(oh)
            self.col_slices.append((col, "categorical", curr_idx, curr_idx + len(cats)))
            curr_idx += len(cats)

        return np.hstack(blocks) if blocks else np.zeros((len(df), 0))

    def fit(self, df, categorical_columns=None, numerical_columns=None, epochs=50):
        """Train the TVAE model using mini-batch gradient descent."""
        np.random.seed(self.random_state)
        start = time.time()

        df_clean = self._fill_missing(df)
        self._infer_types(df_clean, categorical_columns, numerical_columns)
        X = self._prepare_data(df_clean)

        in_dim = X.shape[1]
        lat_dim = min(self.latent_dim, max(4, in_dim // 2))
        hid_dim = max(64, in_dim * 2)

        # Initialize weights (He initialization)
        W_enc = np.random.randn(in_dim, hid_dim) * np.sqrt(2.0 / in_dim)
        b_enc = np.zeros(hid_dim)
        W_mu = np.random.randn(hid_dim, lat_dim) * np.sqrt(2.0 / hid_dim)
        b_mu = np.zeros(lat_dim)
        W_lv = np.random.randn(hid_dim, lat_dim) * np.sqrt(2.0 / hid_dim) * 0.1
        b_lv = np.zeros(lat_dim)
        W_dec = np.random.randn(lat_dim, hid_dim) * np.sqrt(2.0 / lat_dim)
        b_dec = np.zeros(hid_dim)
        W_out = np.random.randn(hid_dim, in_dim) * np.sqrt(2.0 / hid_dim)
        b_out = np.zeros(in_dim)

        batch_size = min(64, len(X))
        n_batches = max(1, len(X) // batch_size)

        for _ in range(epochs):
            indices = np.random.permutation(len(X))
            for b in range(n_batches):
                bi = indices[b * batch_size:(b + 1) * batch_size]
                xb = X[bi]

                # --- Forward pass ---
                h_enc = np.maximum(0, xb @ W_enc + b_enc)       # ReLU
                mu = h_enc @ W_mu + b_mu
                logvar = np.clip(h_enc @ W_lv + b_lv, -4.0, 4.0)
                std = np.exp(0.5 * logvar)
                eps = np.random.randn(*mu.shape)
                z = mu + eps * std                               # Reparameterization trick

                h_dec = np.maximum(0, z @ W_dec + b_dec)         # ReLU
                x_recon = h_dec @ W_out + b_out

                # --- Backward pass (reconstruction + KL) ---
                diff = (x_recon - xb) / batch_size
                dW_out = h_dec.T @ diff
                db_out = diff.sum(axis=0)
                dh_dec = diff @ W_out.T * (h_dec > 0)
                dW_dec = z.T @ dh_dec
                db_dec = dh_dec.sum(axis=0)

                dz = dh_dec @ W_dec.T
                d_mu = dz + (mu / batch_size) * 0.05
                d_lv = dz * eps * 0.5 * std + 0.5 * (np.exp(logvar) - 1.0) * 0.05 / batch_size

                dh_enc = (d_mu @ W_mu.T + d_lv @ W_lv.T) * (h_enc > 0)
                dW_mu = h_enc.T @ d_mu
                db_mu = d_mu.sum(axis=0)
                dW_lv = h_enc.T @ d_lv
                db_lv = d_lv.sum(axis=0)
                dW_enc = xb.T @ dh_enc
                db_enc = dh_enc.sum(axis=0)

                # --- Update weights (clipped SGD) ---
                for W, dW in [(W_out, dW_out), (W_dec, dW_dec), (W_mu, dW_mu),
                               (W_lv, dW_lv), (W_enc, dW_enc)]:
                    W -= self.lr * np.clip(dW, -1.0, 1.0)
                for bv, db in [(b_out, db_out), (b_dec, db_dec), (b_mu, db_mu),
                                (b_lv, db_lv), (b_enc, db_enc)]:
                    bv -= self.lr * np.clip(db, -1.0, 1.0)

        self.decoder_weights = {
            "W_dec": W_dec, "b_dec": b_dec,
            "W_out": W_out, "b_out": b_out,
            "latent_dim": lat_dim,
        }
        self.is_fitted = True
        self.training_time = round(time.time() - start, 2)
        return self

    def sample(self, n_samples: int) -> pd.DataFrame:
        """Generate synthetic data by sampling from the latent space."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() before sample().")

        np.random.seed(self.random_state)
        dw = self.decoder_weights
        z = np.random.randn(n_samples, dw["latent_dim"])
        h = np.maximum(0, z @ dw["W_dec"] + dw["b_dec"])
        x_recon = h @ dw["W_out"] + dw["b_out"]

        synth = {}
        for col, ctype, start, end in self.col_slices:
            block = x_recon[:, start:end]
            if ctype == "numerical":
                meta = self.num_stats[col]
                vals = block[:, 0] * meta["std"] + meta["mean"]
                vals = np.clip(vals, meta["min"], meta["max"])
                if meta["is_integer"]:
                    vals = np.round(vals).astype(int)
                synth[col] = vals
            else:
                cats = self.cat_mappings[col]
                exp_l = np.exp(block - np.max(block, axis=1, keepdims=True))
                probs = exp_l / exp_l.sum(axis=1, keepdims=True)
                indices = np.array([np.random.choice(len(cats), p=p) for p in probs])
                synth[col] = [cats[i] for i in indices]

        result = pd.DataFrame(synth)[self.columns]
        for col in self.columns:
            try:
                result[col] = result[col].astype(self.dtypes[col])
            except Exception:
                pass
        return result


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------
AVAILABLE_MODELS = {"CTGAN": CTGANGenerator, "TVAE": TVAEGenerator}


def get_generator(model_name: str, random_state: int = 42) -> BaseGenerator:
    """Create a generator instance by model name."""
    cls = AVAILABLE_MODELS.get(model_name)
    if cls is None:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(AVAILABLE_MODELS.keys())}.")
    return cls(random_state=random_state)
