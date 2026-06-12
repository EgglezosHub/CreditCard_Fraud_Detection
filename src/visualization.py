import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

def compute_tsne_map(X_scaled, y, random_state, sample_legit=5000):
    #subsample data to maintain t-SNE performance
    y_arr = y.values if hasattr(y, 'values') else np.array(y)
    fraud_idx = np.where(y_arr == 1)[0]
    legit_idx = np.where(y_arr == 0)[0]

    rng = np.random.RandomState(random_state)
    if len(legit_idx) > sample_legit:
        legit_sample = rng.choice(legit_idx, size=sample_legit, replace=False)
    else:
        legit_sample = legit_idx

    selected_idx = np.concatenate([legit_sample, fraud_idx])
    np.random.shuffle(selected_idx)

    X_subset = X_scaled.iloc[selected_idx].values if hasattr(X_scaled, 'iloc') else X_scaled[selected_idx]
    y_subset = y_arr[selected_idx]

    #compute 2D projection
    tsne = TSNE(n_components=2, random_state=random_state, perplexity=30, max_iter=1000, learning_rate='auto', init='pca')
    coords = tsne.fit_transform(X_subset)

    return pd.DataFrame({
        'x': coords[:, 0],
        'y': coords[:, 1],
        'label': y_subset,
    })