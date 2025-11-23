import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

plt.switch_backend('Agg')


def load_atlas(atlas_path):
    with open(atlas_path, 'r') as f:
        return json.load(f)


def sample_from_client_gmm(gmm_stats, samples_per_client, jitter=1e-6):
    weights = np.asarray(gmm_stats.get('weights', []), dtype=float)
    means = np.asarray(gmm_stats.get('means', []), dtype=float)
    covariances = np.asarray(gmm_stats.get('covariances', []), dtype=float)
    classes_seen = gmm_stats.get('classes_seen', [])

    if weights.size == 0 or means.size == 0 or covariances.size == 0:
        return np.empty((0,)), np.empty((0,))

    if weights.sum() == 0:
        return np.empty((0,)), np.empty((0,))

    weights = weights / weights.sum()
    comp_indices = np.random.choice(len(weights), size=samples_per_client, p=weights)
    samples = []
    labels = []
    for idx, comp_idx in enumerate(comp_indices):
        cov = covariances[comp_idx]
        if cov.ndim == 1:
            cov = np.diag(cov)
        else:
            cov = cov + jitter * np.eye(cov.shape[0])
        sample = np.random.multivariate_normal(mean=means[comp_idx], cov=cov)
        samples.append(sample)
        if classes_seen:
            labels.append(classes_seen[idx % len(classes_seen)])
        else:
            labels.append(-1)
    return np.vstack(samples), np.asarray(labels)


def build_tsne(atlas, samples_per_client, perplexity, seed):
    client_gmms = atlas.get('client_gmms', [])
    all_features = []
    all_labels = []
    for gmm_stats in client_gmms:
        feats, labels = sample_from_client_gmm(gmm_stats, samples_per_client)
        if feats.size == 0:
            continue
        all_features.append(feats)
        all_labels.append(labels)
    if not all_features:
        return None, None, None
    features = np.vstack(all_features)
    labels = np.concatenate(all_labels)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, init='random')
    coords = tsne.fit_transform(features)
    return coords, labels, features.shape[0]


def visualize_atlas_tsne(atlas_path, output_path, samples_per_client, perplexity, seed, title=None):
    atlas = load_atlas(atlas_path)
    coords, labels, total_samples = build_tsne(atlas, samples_per_client, perplexity, seed)
    if coords is None:
        raise ValueError('No valid client GMM statistics found in the atlas.')

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap='tab10', s=10, alpha=0.7)
    unique_labels = sorted(set(labels.tolist()))
    if unique_labels and unique_labels != [-1]:
        legend1 = plt.legend(*scatter.legend_elements(), title='Class')
        plt.gca().add_artist(legend1)
    plt.title(title or 'Atlas t-SNE projection')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    return {
        'output_path': output_path,
        'total_samples': int(total_samples),
        'classes_covered': atlas.get('classes_covered', []),
    }


def main():
    parser = argparse.ArgumentParser(description='Visualize a Global Atlas with t-SNE.')
    parser.add_argument('--atlas-path', required=True, help='Path to the serialized atlas JSON file')
    parser.add_argument('--output', default='artifacts/plots/atlas_tsne.png', help='Path to save the t-SNE scatter plot image')
    parser.add_argument('--samples-per-client', type=int, default=200, help='Number of synthetic samples to draw from each client GMM')
    parser.add_argument('--perplexity', type=float, default=30.0, help='t-SNE perplexity')
    parser.add_argument('--seed', type=int, default=1, help='Random seed for reproducibility')
    parser.add_argument('--title', type=str, default=None, help='Optional title for the plot')
    args = parser.parse_args()

    np.random.seed(args.seed)
    summary = visualize_atlas_tsne(
        atlas_path=args.atlas_path,
        output_path=args.output,
        samples_per_client=args.samples_per_client,
        perplexity=args.perplexity,
        seed=args.seed,
        title=args.title,
    )
    print(f"Saved t-SNE plot to {summary['output_path']}")
    print(f"Total synthetic samples: {summary['total_samples']}")
    print(f"Classes covered: {summary['classes_covered']}")


if __name__ == '__main__':
    main()
