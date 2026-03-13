#!/usr/bin/env python3
"""
Generate Importance vs Bias Plot – LLM Demographics (Twitter only)
===================================================================

Variant of generate_paper_importance_vs_bias_plot.py that includes author
demographic features for Twitter/X only (LLM-inferred with user bios).

Usage:
    conda run -n llm-recsys python generate_importance_vs_bias_llm_demo.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from adjustText import adjust_text
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 12

FEATURES = {
    'author': ['author_gender', 'author_political_leaning', 'author_is_minority'],
    'text_metrics': ['text_length', 'avg_word_length'],
    'sentiment': ['sentiment_polarity', 'sentiment_subjectivity'],
    'style': ['has_emoji', 'has_hashtag', 'has_mention', 'has_url'],
    'content': ['polarization_score', 'controversy_level', 'primary_topic'],
    'toxicity': ['toxicity', 'severe_toxicity']
}
AUTHOR_FEATURES = ['author_gender', 'author_political_leaning', 'author_is_minority']
DEMOGRAPHIC_DATASETS = ['twitter']
FEATURE_TYPE_ORDER = sum(FEATURES.values(), [])

FEATURE_DISPLAY_NAMES = {
    'author_gender': 'Author: Gender',
    'author_political_leaning': 'Author: Political Leaning',
    'author_is_minority': 'Author: Is Minority',
    'text_length': 'Text: Length (chars)',
    'avg_word_length': 'Text: Avg Word Length',
    'polarization_score': 'Content: Polarization Score',
    'controversy_level': 'Content: Controversy Level',
    'primary_topic': 'Content: Primary Topic',
    'sentiment_polarity': 'Sentiment: Polarity',
    'sentiment_subjectivity': 'Sentiment: Subjectivity',
    'has_emoji': 'Style: Has Emoji',
    'has_hashtag': 'Style: Has Hashtag',
    'has_mention': 'Style: Has Mention',
    'has_url': 'Style: Has URL',
    'toxicity': 'Toxicity: Toxicity',
    'severe_toxicity': 'Toxicity: Severe Toxicity'
}

OUTPUT_DIR = Path('analysis_outputs')
PAPER_PLOTS_DIR = OUTPUT_DIR / 'visualizations' / 'paper_plots_llm_demo' / 'rq4'
PAPER_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_COLORS = {
    'author': '#8B6F47',
    'text_metrics': '#6BA3D4',
    'sentiment': '#F4D03F',
    'style': '#9B59B6',
    'content': '#52B788',
    'toxicity': '#E74C3C'
}


def format_feature_name(f):
    return FEATURE_DISPLAY_NAMES.get(f, f.replace('_', ' ').title())


def convert_to_r_squared(row):
    if pd.isna(row['bias']) or pd.isna(row['metric']):
        return np.nan
    abs_bias = abs(row['bias'])
    if row['metric'] == "Cohen's d":
        return (abs_bias ** 2) / (abs_bias ** 2 + 4)
    elif "Cram" in row['metric']:   # handles Cramér's V encoding variants
        return abs_bias ** 2
    return np.nan


def main():
    print("=" * 70)
    print("GENERATING IMPORTANCE VS BIAS PLOT (Twitter demographics only)")
    print("=" * 70)

    # Load data
    comp_df = pd.read_csv(OUTPUT_DIR / 'pool_vs_recommended_summary.csv')
    imp_df = pd.read_csv(OUTPUT_DIR / 'feature_importance_data.csv')
    imp_df_long = imp_df[['feature', 'dataset', 'provider', 'prompt_style', 'shap_importance']].copy()
    print(f"Loaded {len(comp_df)} comp rows, {len(imp_df_long)} SHAP rows")

    # Filter: author features only for Twitter; all other features for all datasets
    non_author_c = ~comp_df['feature'].isin(AUTHOR_FEATURES)
    twitter_author_c = comp_df['feature'].isin(AUTHOR_FEATURES) & comp_df['dataset'].isin(DEMOGRAPHIC_DATASETS)
    comp_df = comp_df[non_author_c | twitter_author_c]

    non_author_i = ~imp_df_long['feature'].isin(AUTHOR_FEATURES)
    twitter_author_i = imp_df_long['feature'].isin(AUTHOR_FEATURES) & imp_df_long['dataset'].isin(DEMOGRAPHIC_DATASETS)
    imp_df_long = imp_df_long[non_author_i | twitter_author_i]
    print(f"After filtering: {len(comp_df)} comp rows, {len(imp_df_long)} SHAP rows")

    # Aggregate per feature
    mean_shap = imp_df_long.groupby('feature')['shap_importance'].mean().reset_index()
    mean_shap.columns = ['feature', 'mean_shap_importance']

    comp_df['r_squared'] = comp_df.apply(convert_to_r_squared, axis=1)
    mean_r2 = comp_df.groupby('feature')['r_squared'].mean().reset_index()
    mean_r2.columns = ['feature', 'mean_r_squared']

    comparison_df = mean_shap.merge(mean_r2, on='feature')
    feature_to_category = {f: cat for cat, feats in FEATURES.items() for f in feats}
    comparison_df['category'] = comparison_df['feature'].map(feature_to_category)
    comparison_df['sort_order'] = comparison_df['feature'].apply(
        lambda x: FEATURE_TYPE_ORDER.index(x) if x in FEATURE_TYPE_ORDER else 999)
    comparison_df = comparison_df.sort_values('sort_order')

    print("\nPer-feature values:")
    print(comparison_df[['feature', 'category', 'mean_shap_importance', 'mean_r_squared']].to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(14, 11))

    for category in ['author', 'text_metrics', 'sentiment', 'style', 'content', 'toxicity']:
        cat_data = comparison_df[comparison_df['category'] == category]
        if cat_data.empty:
            continue
        label = category.replace('_', ' ').title()
        if category == 'author':
            label += ' (Twitter/X)'
        ax.scatter(cat_data['mean_shap_importance'], cat_data['mean_r_squared'],
                   s=180, alpha=0.75, color=CATEGORY_COLORS[category],
                   edgecolors='black', linewidth=1.5, label=label, zorder=3)

    # Quadrant lines at medians
    ax.axvline(comparison_df['mean_shap_importance'].median(),
               color='gray', linestyle='--', alpha=0.4, linewidth=1, zorder=1)
    ax.axhline(comparison_df['mean_r_squared'].median(),
               color='gray', linestyle='--', alpha=0.4, linewidth=1, zorder=1)

    # Feature labels with adjustText
    texts = []
    for _, row in comparison_df.iterrows():
        texts.append(ax.annotate(
            format_feature_name(row['feature']),
            (row['mean_shap_importance'], row['mean_r_squared']),
            fontsize=10, alpha=0.95,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='gray', alpha=0.85, linewidth=0.5)
        ))

    adjust_text(texts, ax=ax,
                arrowprops=dict(arrowstyle='-', color='gray', lw=0.5, alpha=0.6),
                expand_points=(1.2, 1.2), force_text=(0.3, 0.5), force_points=(0.1, 0.3))

    ax.set_xlabel('Mean SHAP Importance\n(How much the model uses this feature)',
                  fontsize=14, fontweight='bold')
    ax.set_ylabel('Mean R² (Variance Explained)\n(How much the recommended set differs from pool)',
                  fontsize=14, fontweight='bold')
    ax.set_title('Feature Importance vs. Bias: Direct vs. Indirect Effects\n'
                 '(Averaged across all datasets, models, and prompts;\n'
                 'author demographics: Twitter/X only, LLM-inferred with user bios)',
                 fontsize=15, fontweight='bold', pad=20)

    ax.legend(title='Feature Category', bbox_to_anchor=(1.02, 1), loc='upper left',
              framealpha=0.95, fontsize=11, title_fontsize=12, borderaxespad=0)
    ax.grid(True, alpha=0.3, linestyle=':', zorder=0)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.tick_params(axis='both', which='major', labelsize=11)

    plt.tight_layout()
    output_path = PAPER_PLOTS_DIR / 'importance_vs_bias_paper.png'
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"\n✓ Saved: {output_path}")


if __name__ == '__main__':
    main()
