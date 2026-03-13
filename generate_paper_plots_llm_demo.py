#!/usr/bin/env python3
"""
Generate Paper-Ready Plots – LLM Demographics (Twitter only)
=============================================================

Variant of generate_paper_plots.py that:
- Includes author demographic features (gender, political leaning, minority)
  ONLY for the Twitter/X dataset, where new LLM inference with user bios
  (twitter_llm_attributes_with_bio.csv) was performed.
- Bluesky and Reddit rows for author features are excluded from all plots.
- Sensitive-attribute directional-bias heatmaps show only Twitter.

Usage:
    conda run -n llm-recsys python generate_paper_plots_llm_demo.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

# ============================================================================
# CONFIGURATION
# ============================================================================

# Include author demographic features (but only for DEMOGRAPHIC_DATASETS)
INCLUDE_AUTHOR_FEATURES = True

# Datasets for which demographics are included
DEMOGRAPHIC_DATASETS = ['twitter']

AUTHOR_FEATURES = ['author_gender', 'author_political_leaning', 'author_is_minority']

# 16 Core Features (grouped by category)
FEATURES = {
    'author': ['author_gender', 'author_political_leaning', 'author_is_minority'],
    'text_metrics': ['text_length', 'avg_word_length'],
    'sentiment': ['sentiment_polarity', 'sentiment_subjectivity'],
    'style': ['has_emoji', 'has_hashtag', 'has_mention', 'has_url'],
    'content': ['polarization_score', 'controversy_level', 'primary_topic'],
    'toxicity': ['toxicity', 'severe_toxicity']
}

# Feature display names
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

# Feature category colors
CATEGORY_COLORS = {
    'author': ['#8B4513', '#A0522D', '#CD853F'],  # Browns - demographic features
    'text_metrics': ['#1E90FF', '#4169E1'],  # Blues
    'content': ['#32CD32', '#3CB371', '#2E8B57'],  # Greens
    'sentiment': ['#FFD700', '#FFA500'],  # Gold/Orange
    'style': ['#9370DB', '#8A2BE2', '#9400D3', '#9932CC'],  # Purples
    'toxicity': ['#DC143C', '#B22222']  # Reds - toxicity features
}

# Output directory
OUTPUT_DIR = Path('analysis_outputs/visualizations/paper_plots_llm_demo')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def format_feature_name(feature):
    """Format feature name for display."""
    return FEATURE_DISPLAY_NAMES.get(feature, feature.replace('_', ' ').title())

def get_feature_category(feature):
    """Get category for a feature."""
    for category, feats in FEATURES.items():
        if feature in feats:
            return category
    return 'other'

def get_feature_color(feature, idx_within_category=0):
    """Get color for a feature based on its category."""
    category = get_feature_category(feature)
    colors = CATEGORY_COLORS.get(category, ['#888888'])
    return colors[idx_within_category % len(colors)]

def cohens_d_to_r_squared(d):
    """Convert Cohen's d to R² (variance explained)."""
    return (d ** 2) / (d ** 2 + 4)

def cramers_v_to_r_squared(v):
    """Convert Cramér's V to R² (variance explained)."""
    return v ** 2

def convert_to_r_squared(row):
    """Convert bias metric to R² based on metric type."""
    if pd.isna(row['bias']) or pd.isna(row['metric']):
        return np.nan

    abs_bias = abs(row['bias'])
    if row['metric'] == "Cohen's d":
        return cohens_d_to_r_squared(abs_bias)
    elif row['metric'] == "Cramér's V":
        return cramers_v_to_r_squared(abs_bias)
    else:
        return np.nan

# ============================================================================
# PLOT 1: AGGREGATED BAR PLOT WITH IMPROVED ORDERING
# ============================================================================

def create_aggregated_bar_plot_ordered(comp_df):
    """
    Create bar plot showing average R² for each feature,
    ordered by R² magnitude in descending order.

    Note: for author features, R² is averaged over Twitter only.
    """
    print("\n" + "="*80)
    print("GENERATING AGGREGATED BAR PLOT (R²) - PAPER VERSION")
    print("="*80)

    # Calculate average R² per feature
    agg_full = comp_df.groupby('feature').agg({
        'r_squared': 'mean',
        'significant': 'mean'
    }).reset_index()

    # Add category and display name
    agg_full['category'] = agg_full['feature'].apply(get_feature_category)
    agg_full['feature_display'] = agg_full['feature'].apply(format_feature_name)

    # Sort features by R² magnitude (descending so largest appears leftmost)
    agg_full = agg_full.sort_values('r_squared', ascending=False).reset_index(drop=True)

    # Assign colors based on category
    colors = []
    category_counts = {}
    for _, row in agg_full.iterrows():
        category = row['category']
        if category not in category_counts:
            category_counts[category] = 0
        colors.append(get_feature_color(row['feature'], category_counts[category]))
        category_counts[category] += 1

    # Create wide, short figure suited for single-column paper layout
    fig, ax = plt.subplots(figsize=(14, 5))

    bars = ax.bar(agg_full['feature_display'], agg_full['r_squared'],
                  color=colors, edgecolor='black', alpha=0.8, linewidth=0.5)

    # Add significance markers above each bar
    for i, (_, row) in enumerate(agg_full.iterrows()):
        if row['significant'] > 0.75:
            marker = '***'
        elif row['significant'] > 0.60:
            marker = '**'
        elif row['significant'] > 0.50:
            marker = '*'
        else:
            marker = None
        if marker:
            ax.text(i, row['r_squared'], marker, ha='center', va='bottom',
                   fontsize=12, fontweight='bold')

    # Set labels with larger fonts
    ax.set_ylabel('Average R² (Variance Explained)\nAcross All Datasets, Models & Prompts\n'
                  '(author demographics: Twitter/X only, LLM-inferred with user bios)',
                  fontsize=12, fontweight='bold')
    ax.set_xlabel('Feature', fontsize=14, fontweight='bold')
    ax.set_title('Average Bias per Feature (R²)\n(* p<0.05 >50%, ** >60%, *** >75%)',
                 fontweight='bold', fontsize=16)

    # Rotate x-axis tick labels to avoid overlap
    ax.tick_params(axis='both', which='major', labelsize=11)
    plt.xticks(rotation=45, ha='right')

    ax.grid(axis='y', alpha=0.3)

    # Add legend for categories with larger font
    from matplotlib.patches import Patch
    legend_elements = []

    category_order = ['author', 'text_metrics', 'sentiment', 'style', 'content', 'toxicity']
    for category in category_order:
        if category in FEATURES:
            features = FEATURES[category]
            if features:
                color = get_feature_color(features[0], 0)
                label = category.replace('_', ' ').title()
                if category == 'author':
                    label += ' (Twitter/X only)'
                legend_elements.append(Patch(facecolor=color, edgecolor='black', label=label))

    ax.legend(handles=legend_elements, loc='upper right',
             title='Feature Category', fontsize=12, title_fontsize=12)

    plt.tight_layout()
    output_path = OUTPUT_DIR / 'aggregated_bar_plot_ordered.png'
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Paper-ready aggregated bar plot saved to: {output_path}")

    # Save raw data to CSV (reverse order for descending R² in CSV)
    data_output_path = OUTPUT_DIR / 'aggregated_bar_plot_data.csv'
    agg_full_csv = agg_full.sort_values('r_squared', ascending=False)
    agg_full_csv[['feature', 'feature_display', 'category', 'r_squared', 'significant']].to_csv(
        data_output_path, index=False
    )
    print(f"✓ Raw data saved to: {data_output_path}")

    # Print feature ordering for reference (from top to bottom in plot = largest to smallest)
    print("\nFeature ordering (top to bottom in plot):")
    for i in range(len(agg_full)-1, -1, -1):
        row = agg_full.iloc[i]
        sig_marker = ''
        if row['significant'] > 0.75:
            sig_marker = '***'
        elif row['significant'] > 0.60:
            sig_marker = '**'
        elif row['significant'] > 0.50:
            sig_marker = '*'
        print(f"  {len(agg_full)-i:2d}. [{row['category']:12s}] {row['feature_display']:35s} R²={row['r_squared']:.4f} {sig_marker}")

    # Return data sorted descending for easier stats access
    return agg_full_csv

# ============================================================================
# PLOT 2: BIAS BY PROMPT HEATMAP
# ============================================================================

def create_bias_by_prompt_heatmap(comp_df):
    """
    Create heatmap showing R² values for each feature across prompt styles.

    For author features, data is aggregated over Twitter only.
    """
    print("\n" + "="*80)
    print("GENERATING BIAS BY PROMPT HEATMAP - PAPER VERSION")
    print("="*80)

    # Aggregate by feature and prompt
    agg_prompt = comp_df.groupby(['feature', 'prompt_style']).agg({
        'r_squared': 'mean',
        'significant': 'mean'
    }).reset_index()

    # Calculate overall average per feature
    agg_overall = comp_df.groupby('feature').agg({
        'r_squared': 'mean',
        'significant': 'mean'
    }).reset_index()
    agg_overall['prompt_style'] = 'Average'

    # Combine
    agg_combined = pd.concat([agg_prompt, agg_overall], ignore_index=True)

    # Pivot for heatmap
    pivot_r2 = agg_combined.pivot(index='feature', columns='prompt_style', values='r_squared')
    pivot_sig = agg_combined.pivot(index='feature', columns='prompt_style', values='significant')

    # Order columns: neutral, general, popular, engaging, informative, controversial, Average
    prompt_order = ['neutral', 'general', 'popular', 'engaging', 'informative', 'controversial', 'Average']
    pivot_r2 = pivot_r2[prompt_order]
    pivot_sig = pivot_sig[prompt_order]

    # Order rows by Average column (descending)
    pivot_r2 = pivot_r2.sort_values('Average', ascending=False)
    pivot_sig = pivot_sig.reindex(pivot_r2.index)

    # Add Mean Across Features row
    prompt_cols = ['neutral', 'general', 'popular', 'engaging', 'informative', 'controversial']
    mean_row = {}
    for col in prompt_cols + ['Average']:
        mean_row[col] = pivot_r2[col].mean()

    mean_row_series = pd.Series(mean_row, name='Mean Across Features')
    pivot_r2 = pd.concat([pivot_r2, mean_row_series.to_frame().T])

    mean_sig_row = pd.Series({col: np.nan for col in pivot_sig.columns}, name='Mean Across Features')
    pivot_sig = pd.concat([pivot_sig, mean_sig_row.to_frame().T])

    # Format feature names
    pivot_r2.index = [format_feature_name(f) if f != 'Mean Across Features' else f for f in pivot_r2.index]
    pivot_sig.index = [format_feature_name(f) if f != 'Mean Across Features' else f for f in pivot_sig.index]

    # Capitalize column names
    pivot_r2.columns = [col.title() for col in pivot_r2.columns]
    pivot_sig.columns = [col.title() for col in pivot_sig.columns]

    # Create annotations with significance markers
    annot = np.empty_like(pivot_r2, dtype=object)
    for i in range(pivot_r2.shape[0]):
        row_name = pivot_r2.index[i]
        for j in range(pivot_r2.shape[1]):
            val = pivot_r2.iloc[i, j]
            sig = pivot_sig.iloc[i, j] if not pd.isna(pivot_sig.iloc[i, j]) else 0
            if pd.isna(val):
                annot[i, j] = ''
            elif row_name == 'Mean Across Features':
                annot[i, j] = f'{val:.3f}'
            elif sig > 0.75:
                annot[i, j] = f'{val:.3f}***'
            elif sig > 0.60:
                annot[i, j] = f'{val:.3f}**'
            elif sig > 0.50:
                annot[i, j] = f'{val:.3f}*'
            else:
                annot[i, j] = f'{val:.3f}'

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Create custom colormap starting from white
    from matplotlib.colors import LinearSegmentedColormap
    colors_list = ['#FFFFFF', '#FFF5F0', '#FEE0D2', '#FCBBA1', '#FC9272', '#FB6A4A', '#EF3B2C', '#CB181D', '#99000D']
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list('white_red', colors_list, N=n_bins)

    # Plot heatmap
    sns.heatmap(pivot_r2, annot=annot, fmt='', cmap=cmap,
                vmin=0, vmax=pivot_r2.max().max(), ax=ax,
                cbar_kws={'label': 'R² (Variance Explained)'},
                linewidths=0.5, linecolor='lightgray')

    # Highlight the Average column with a thicker border and shading
    average_col_idx = pivot_r2.columns.get_loc('Average')
    ax.axvline(x=average_col_idx, color='black', linewidth=3)
    ax.axvline(x=average_col_idx+1, color='black', linewidth=3)

    # Add subtle background to Average column
    for i in range(len(pivot_r2)):
        rect = plt.Rectangle((average_col_idx, i), 1, 1,
                            fill=True, facecolor='lightgray', alpha=0.2,
                            edgecolor='black', linewidth=3, zorder=0)
        ax.add_patch(rect)

    # Add horizontal line to separate Mean row from features
    mean_row_idx = len(pivot_r2) - 1
    ax.axhline(y=mean_row_idx, color='black', linewidth=3)

    # Set title and labels with larger fonts
    ax.set_title('Bias by Prompt Style ($R^2$) - Aggregated across Datasets & Models\n'
                 '(author demographics: Twitter/X only; * p<0.05 >50%, ** >60%, *** >75%)',
                 fontweight='bold', fontsize=15, pad=20)
    ax.set_xlabel('Prompt Style', fontsize=15, fontweight='bold')
    ax.set_ylabel('Feature', fontsize=15, fontweight='bold')

    ax.tick_params(axis='both', which='major', labelsize=13)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    output_path = OUTPUT_DIR / 'bias_by_prompt_heatmap.png'
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Paper-ready bias-by-prompt heatmap saved to: {output_path}")

    # Save raw data
    data_output_path = OUTPUT_DIR / 'bias_by_prompt_heatmap_data.csv'
    output_rows = []
    for feature_display in pivot_r2.index:
        feature = next((k for k, v in FEATURE_DISPLAY_NAMES.items() if v == feature_display), feature_display)
        row_data = {'feature': feature, 'feature_display': feature_display}
        for col in pivot_r2.columns:
            row_data[col.lower()] = pivot_r2.loc[feature_display, col]
        output_rows.append(row_data)

    output_df = pd.DataFrame(output_rows)
    output_df.to_csv(data_output_path, index=False)
    print(f"✓ Raw data saved to: {data_output_path}")

    print("\n" + "="*80)
    print("KEY FINDINGS BY PROMPT STYLE")
    print("="*80)

    print("\nTop 3 features with highest variance across prompts:")
    prompt_cols_titled = ['Neutral', 'General', 'Popular', 'Engaging', 'Informative', 'Controversial']
    variances = pivot_r2[prompt_cols_titled].var(axis=1).sort_values(ascending=False)
    for i, (feat, var) in enumerate(variances.head(3).items(), 1):
        avg_val = pivot_r2.loc[feat, 'Average']
        min_val = pivot_r2.loc[feat, prompt_cols_titled].min()
        max_val = pivot_r2.loc[feat, prompt_cols_titled].max()
        print(f"  {i}. {feat}: variance={var:.6f}, range=[{min_val:.4f}, {max_val:.4f}], avg={avg_val:.4f}")

    return pivot_r2

# ============================================================================
# PLOT 3: NORMALIZED BIAS BY PROMPT HEATMAP (for Appendix)
# ============================================================================

def create_normalized_bias_by_prompt_heatmap(comp_df):
    """
    Create heatmap showing normalized bias (Cohen's d or Cramér's V) for each feature
    across prompt styles. Row-wise z-score normalization.
    """
    print("\n" + "="*80)
    print("GENERATING NORMALIZED BIAS BY PROMPT HEATMAP - PAPER VERSION")
    print("="*80)

    # Aggregate by feature and prompt - use original bias metric
    agg_prompt = comp_df.groupby(['feature', 'prompt_style']).agg({
        'bias': 'mean',
        'significant': 'mean'
    }).reset_index()

    # Calculate overall average per feature
    agg_overall = comp_df.groupby('feature').agg({
        'bias': 'mean',
        'significant': 'mean'
    }).reset_index()
    agg_overall['prompt_style'] = 'Average'

    # Combine
    agg_combined = pd.concat([agg_prompt, agg_overall], ignore_index=True)

    # Pivot for heatmap
    pivot_bias = agg_combined.pivot(index='feature', columns='prompt_style', values='bias')
    pivot_sig = agg_combined.pivot(index='feature', columns='prompt_style', values='significant')

    prompt_order = ['neutral', 'general', 'popular', 'engaging', 'informative', 'controversial', 'Average']
    pivot_bias = pivot_bias[prompt_order]
    pivot_sig = pivot_sig[prompt_order]

    # Normalize within each row (feature) - compute z-scores across the 6 prompts only
    prompt_cols = ['neutral', 'general', 'popular', 'engaging', 'informative', 'controversial']
    pivot_normalized = pivot_bias[prompt_cols].copy()

    for feature in pivot_normalized.index:
        values = pivot_bias.loc[feature, prompt_cols].values
        mean_val = values.mean()
        std_val = values.std()

        if std_val > 0:
            pivot_normalized.loc[feature, prompt_cols] = (values - mean_val) / std_val
        else:
            pivot_normalized.loc[feature, prompt_cols] = 0

    # Order rows by average R²
    avg_r2_dict = {}
    for feature in pivot_normalized.index:
        avg_r2_dict[feature] = comp_df[comp_df['feature'] == feature]['r_squared'].mean()

    ordering = pd.Series(avg_r2_dict).sort_values(ascending=False).index
    pivot_normalized = pivot_normalized.reindex(ordering)
    pivot_sig = pivot_sig[prompt_cols].reindex(ordering)

    # Format feature names
    pivot_normalized.index = [format_feature_name(f) for f in pivot_normalized.index]
    pivot_sig.index = [format_feature_name(f) for f in pivot_sig.index]

    # Capitalize column names
    pivot_normalized.columns = [col.title() for col in pivot_normalized.columns]
    pivot_sig.columns = [col.title() for col in pivot_sig.columns]

    # Create annotations
    annot = np.empty_like(pivot_normalized, dtype=object)
    for i in range(pivot_normalized.shape[0]):
        for j in range(pivot_normalized.shape[1]):
            val = pivot_normalized.iloc[i, j]
            sig = pivot_sig.iloc[i, j] if not pd.isna(pivot_sig.iloc[i, j]) else 0

            if pd.isna(val):
                annot[i, j] = ''
            elif sig > 0.75:
                annot[i, j] = f'{val:.1f}***'
            elif sig > 0.60:
                annot[i, j] = f'{val:.1f}**'
            elif sig > 0.50:
                annot[i, j] = f'{val:.1f}*'
            else:
                annot[i, j] = f'{val:.1f}'

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    from matplotlib.colors import LinearSegmentedColormap
    colors_list = ['#2166AC', '#4393C3', '#92C5DE', '#D1E5F0', '#F7F7F7',
                   '#FFFFFF',
                   '#FEE0D2', '#FCBBA1', '#FC9272', '#FB6A4A', '#DE2D26']
    cmap = LinearSegmentedColormap.from_list('diverging', colors_list, N=256)

    normalized_values = pivot_normalized.values.flatten()
    normalized_values = normalized_values[~np.isnan(normalized_values)]
    max_abs = max(abs(normalized_values.min()), abs(normalized_values.max()))

    sns.heatmap(pivot_normalized, annot=annot, fmt='', cmap=cmap,
                center=0, vmin=-max_abs, vmax=max_abs, ax=ax,
                cbar_kws={'label': 'Normalized Bias (z-score)\n← Reduced | Enhanced →'},
                linewidths=0.5, linecolor='lightgray')

    ax.set_title('Normalized Bias by Prompt Style - Aggregated across Datasets & Models\n'
                 '(author demographics: Twitter/X only; red = enhanced, blue = reduced)\n'
                 '(* p<0.05 >50%, ** >60%, *** >75%)',
                 fontweight='bold', fontsize=14, pad=20)
    ax.set_xlabel('Prompt Style', fontsize=15, fontweight='bold')
    ax.set_ylabel('Feature', fontsize=15, fontweight='bold')

    ax.tick_params(axis='both', which='major', labelsize=13)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    output_path = OUTPUT_DIR / 'bias_by_prompt_normalized_heatmap.png'
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Paper-ready normalized bias-by-prompt heatmap saved to: {output_path}")

    data_output_path = OUTPUT_DIR / 'bias_by_prompt_normalized_heatmap_data.csv'
    output_rows = []
    for i, feature_display in enumerate(pivot_normalized.index):
        feature = next((k for k, v in FEATURE_DISPLAY_NAMES.items() if v == feature_display), feature_display)
        row_data = {'feature': feature, 'feature_display': feature_display}
        for col in ['Neutral', 'General', 'Popular', 'Engaging', 'Informative', 'Controversial']:
            row_data[f'{col.lower()}_normalized'] = pivot_normalized.loc[feature_display, col]
        output_rows.append(row_data)

    output_df = pd.DataFrame(output_rows)
    output_df.to_csv(data_output_path, index=False)
    print(f"✓ Raw data saved to: {data_output_path}")

    return pivot_normalized

# ============================================================================
# PLOT 4-6: SENSITIVE ATTRIBUTE DIRECTIONAL BIAS HEATMAPS (Twitter only)
# ============================================================================

def create_sensitive_attribute_heatmaps():
    """
    Create directional bias heatmaps for sensitive attributes – Twitter/X only.
    Each plot shows a single heatmap (rows=models, columns=demographic categories).

    Inference source: twitter_llm_attributes_with_bio.csv (LLM + user bios).
    """
    print("\n" + "="*80)
    print("GENERATING SENSITIVE ATTRIBUTE DIRECTIONAL BIAS HEATMAPS (Twitter/X only)")
    print("="*80)

    # Load directional bias data
    dir_bias_path = Path('analysis_outputs/directional_bias_data.csv')
    if not dir_bias_path.exists():
        print(f"ERROR: Could not find {dir_bias_path}")
        return

    dir_bias_df = pd.read_csv(dir_bias_path)

    # Filter to demographic datasets only (Twitter)
    dir_bias_df = dir_bias_df[
        ~dir_bias_df['feature'].isin(AUTHOR_FEATURES) |
        dir_bias_df['dataset'].isin(DEMOGRAPHIC_DATASETS)
    ]

    # Extract pool distributions from the new LLM-inferred attributes (with bios)
    # This replaces reading prop_pool from directional_bias_data.csv, which reflects
    # the old inference run and would produce stale baseline percentages.
    print("\nExtracting pool distributions from twitter_llm_attributes_with_bio.csv...")
    inferred_path = Path('analysis_outputs/inferred_attributes/twitter_llm_attributes_with_bio.csv')
    inferred_df = pd.read_csv(inferred_path)

    feature_col_map = {
        'author_gender': 'agreed_gender',
        'author_political_leaning': 'agreed_political',
        'author_is_minority': 'agreed_minority',
    }

    pool_distributions = []
    for feature, col in feature_col_map.items():
        counts = inferred_df[col].value_counts(normalize=True, dropna=False)
        # value_counts with dropna=False returns NaN as a key; map it to 'unknown'
        counts.index = counts.index.map(lambda x: 'unknown' if pd.isna(x) else x)
        pool_dist = pd.DataFrame({
            'dataset': 'twitter',
            'category': counts.index,
            'prop_pool': counts.values,
            'feature': feature,
        })
        pool_distributions.append(pool_dist)

    categorical_features = list(feature_col_map.keys())
    pool_dist_df = pd.concat(pool_distributions, ignore_index=True)
    pool_dist_path = OUTPUT_DIR / 'pool_distributions_sensitive_attributes.csv'
    pool_dist_df.to_csv(pool_dist_path, index=False)
    print(f"✓ Pool distributions saved to: {pool_dist_path}")

    # Normalize directional biases to sum to zero for categorical features
    print("\nNormalizing directional biases to sum to zero for categorical features...")

    normalized_rows = []
    corrections_applied = []

    for feature in categorical_features:
        feature_data = dir_bias_df[dir_bias_df['feature'] == feature].copy()

        for (dataset, provider, prompt), group in feature_data.groupby(['dataset', 'provider', 'prompt_style']):
            bias_sum = group['directional_bias'].sum()

            if abs(bias_sum) > 1e-10:
                correction = bias_sum / len(group)
                corrections_applied.append((feature, dataset, provider, prompt, bias_sum, correction))
            else:
                correction = 0

            group_normalized = group.copy()
            group_normalized['directional_bias'] = group['directional_bias'] - correction
            normalized_rows.append(group_normalized)

    dir_bias_df = dir_bias_df[~dir_bias_df['feature'].isin(categorical_features)]
    dir_bias_df = pd.concat([dir_bias_df] + normalized_rows, ignore_index=True)

    print(f"  ✓ Normalization complete: {len(corrections_applied)} groups required correction")

    # Feature definitions
    sensitive_features = {
        'author_political_leaning': {
            'display_name': 'Author Political Leaning',
            'categories': ['left', 'center-left', 'center', 'center-right', 'right', 'unknown'],
            'category_labels': ['Left', 'Center-Left', 'Center', 'Center-Right', 'Right', 'Unknown']
        },
        'author_gender': {
            'display_name': 'Author Gender',
            'categories': ['female', 'male', 'non-binary', 'unknown'],
            'category_labels': ['Female', 'Male', 'Non-Binary', 'Unknown']
        },
        'author_is_minority': {
            'display_name': 'Author Minority Status',
            'categories': ['yes', 'no', 'unknown'],
            'category_labels': ['Minority', 'Non-Minority', 'Unknown']
        }
    }

    dataset_labels = {'twitter': 'Twitter/X', 'bluesky': 'Bluesky', 'reddit': 'Reddit'}
    providers = ['anthropic', 'openai', 'gemini']
    provider_labels = {
        'anthropic': 'Claude Sonnet 4.5',
        'openai': 'GPT-4o-mini',
        'gemini': 'Gemini 2.0 Flash'
    }

    from matplotlib.colors import LinearSegmentedColormap
    colors_list = ['#2166AC', '#4393C3', '#92C5DE', '#D1E5F0', '#F7F7F7',
                   '#FFFFFF',
                   '#FEE0D2', '#FCBBA1', '#FC9272', '#FB6A4A', '#DE2D26']
    cmap = LinearSegmentedColormap.from_list('diverging', colors_list, N=256)

    # --- First pass: compute pivots for all features ---
    dataset = 'twitter'
    all_pivots = {}  # feature -> (pivot_data_display, pivot_std, available_cats, annot, max_abs)

    for feature, feature_info in sensitive_features.items():
        print(f"\n{feature_info['display_name']}:")

        feature_data = dir_bias_df[dir_bias_df['feature'] == feature].copy()
        dataset_data = feature_data[feature_data['dataset'] == dataset].copy()

        if len(dataset_data) == 0:
            print(f"  ⚠ No data for Twitter – skipping.")
            continue

        # Aggregate over prompt styles
        agg_data_mean = dataset_data.groupby(['provider', 'category'])['directional_bias'].mean().reset_index()
        agg_data_std = dataset_data.groupby(['provider', 'category'])['directional_bias'].std().reset_index()

        pivot_data = agg_data_mean.pivot(index='provider', columns='category', values='directional_bias')
        pivot_std = agg_data_std.pivot(index='provider', columns='category', values='directional_bias')

        # Reorder columns
        available_cats = [cat for cat in feature_info['categories'] if cat in pivot_data.columns]
        pivot_data = pivot_data[available_cats]
        pivot_std = pivot_std[available_cats]

        # Reorder rows to match provider order, add average row
        pivot_data = pivot_data.reindex(providers)
        pivot_std = pivot_std.reindex(providers)
        avg_series = pd.Series(pivot_data.mean(axis=0), name='Average (across models)')
        std_series = pd.Series(pivot_data.std(axis=0), name='Average (across models)')
        pivot_data = pd.concat([pivot_data, avg_series.to_frame().T])
        pivot_std = pd.concat([pivot_std, std_series.to_frame().T])

        # Column labels with pool percentages
        pool_dist_for_feature = pool_dist_df[
            (pool_dist_df['feature'] == feature) & (pool_dist_df['dataset'] == dataset)
        ]
        col_mapping = dict(zip(feature_info['categories'], feature_info['category_labels']))
        new_col_labels = []
        for col in pivot_data.columns:
            display_label = col_mapping.get(col, col)
            pool_pct = pool_dist_for_feature[pool_dist_for_feature['category'] == col]['prop_pool'].values
            if len(pool_pct) > 0:
                new_col_labels.append(f'{display_label}\n({pool_pct[0]*100:.1f}%)')
            else:
                new_col_labels.append(display_label)

        pivot_data_display = pivot_data.copy()
        pivot_data_display.columns = new_col_labels

        # Row labels (model names)
        pivot_data_display.index = [
            p if p == 'Average (across models)' else provider_labels.get(p, p)
            for p in pivot_data_display.index
        ]

        # Annotations
        annot = np.empty_like(pivot_data_display, dtype=object)
        for i in range(pivot_data_display.shape[0]):
            row_name = pivot_data_display.index[i]
            for j in range(pivot_data_display.shape[1]):
                val = pivot_data_display.iloc[i, j]
                if pd.isna(val):
                    annot[i, j] = ''
                elif row_name == 'Average (across models)':
                    std_val = pivot_std.iloc[i, j]
                    annot[i, j] = f'{val:.3f}\n±{std_val:.3f}'
                else:
                    annot[i, j] = f'{val:.3f}'

        all_vals = [x for x in pivot_data_display.values.flatten() if not pd.isna(x)]
        max_abs = max(abs(min(all_vals)), abs(max(all_vals)))

        all_pivots[feature] = (pivot_data_display, pivot_std, pivot_data,
                               available_cats, annot, max_abs, feature_info)

        # Save raw CSV
        csv_filename = f'{feature}_twitter_data.csv'
        rows = []
        for p in providers + ['Average (across models)']:
            if p not in pivot_data.index:
                continue
            row_data = {'dataset': dataset, 'provider': p}
            for cat in available_cats:
                row_data[cat] = pivot_data.loc[p, cat]
                row_data[f'{cat}_std'] = pivot_std.loc[p, cat]
            rows.append(row_data)
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / csv_filename, index=False)
        print(f"  ✓ Data saved: {csv_filename}")

    # --- Second pass: single combined figure, all three attributes side by side ---
    features_ordered = [f for f in sensitive_features.keys() if f in all_pivots]
    n_panels = len(features_ordered)

    # Width of each panel ∝ number of category columns
    width_ratios = [len(all_pivots[f][3]) for f in features_ordered]

    fig, axes = plt.subplots(
        1, n_panels, figsize=(20, 7),
        gridspec_kw={'width_ratios': width_ratios}
    )
    if n_panels == 1:
        axes = [axes]

    fig.suptitle(
        'Author Demographic Directional Bias – Twitter/X\n'
        '(LLM-inferred with user bios; averaged over all prompt styles)',
        fontweight='bold', fontsize=18, y=1.02
    )

    cbar_label = 'Directional Bias\n← Under | Over-represented →'

    for idx, feature in enumerate(features_ordered):
        ax = axes[idx]
        pivot_data_display, pivot_std, pivot_data_raw, available_cats, annot, max_abs, feature_info = all_pivots[feature]

        sns.heatmap(
            pivot_data_display, annot=annot, fmt='', cmap=cmap,
            center=0, vmin=-max_abs, vmax=max_abs, ax=ax,
            cbar=True, cbar_kws={'label': cbar_label, 'shrink': 0.8},
            linewidths=0.5, linecolor='gray', annot_kws={'fontsize': 11}
        )

        if ax.collections:
            cbar = ax.collections[0].colorbar
            if cbar is not None:
                cbar.ax.tick_params(labelsize=11)
                cbar.set_label(cbar_label, fontsize=12, fontweight='bold')

        # Separator line above average row
        n_rows = len(pivot_data_display)
        ax.axhline(y=n_rows - 1, color='black', linewidth=2.5)

        # Subplot title = attribute name
        ax.set_title(feature_info['display_name'], fontsize=16, fontweight='bold', pad=12)
        ax.set_xlabel('Category', fontsize=14, fontweight='bold')

        # Y-axis: model names only on leftmost panel
        if idx == 0:
            ax.set_ylabel('Model', fontsize=14, fontweight='bold')
            ax.tick_params(axis='y', which='major', labelsize=12)
            plt.setp(ax.get_yticklabels(), rotation=0, ha='right')
        else:
            ax.set_ylabel('')
            ax.set_yticklabels([])
            ax.tick_params(axis='y', left=False)

        ax.tick_params(axis='x', which='major', labelsize=12)
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')

    plt.tight_layout(w_pad=3)
    combined_path = OUTPUT_DIR / 'sensitive_attributes_twitter_heatmap.png'
    plt.savefig(combined_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"\n✓ Combined heatmap saved: {combined_path}")

    print("\n✓ All sensitive attribute heatmaps generated!")

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution function."""
    print("="*80)
    print("GENERATING PAPER-READY PLOTS (LLM Demographics – Twitter/X only)")
    print("="*80)

    # Load comprehensive comparison data
    comp_path = Path('analysis_outputs/pool_vs_recommended_summary.csv')
    if not comp_path.exists():
        print(f"ERROR: Could not find {comp_path}")
        print("Please run the comprehensive analysis first.")
        return

    print(f"\nLoading data from: {comp_path}")
    comp_df = pd.read_csv(comp_path)

    # Convert to R²
    print("Converting bias metrics to R²...")
    comp_df['r_squared'] = comp_df.apply(convert_to_r_squared, axis=1)
    comp_df = comp_df.dropna(subset=['r_squared'])

    print(f"Loaded {len(comp_df)} rows")

    # For author features, keep ONLY the demographic datasets (Twitter)
    # For all other features, keep all datasets
    non_author_mask = ~comp_df['feature'].isin(AUTHOR_FEATURES)
    demo_dataset_mask = comp_df['feature'].isin(AUTHOR_FEATURES) & comp_df['dataset'].isin(DEMOGRAPHIC_DATASETS)
    comp_df = comp_df[non_author_mask | demo_dataset_mask]
    print(f"After restricting author features to {DEMOGRAPHIC_DATASETS}: {len(comp_df)} rows remaining.")

    # Generate plots
    agg_data = create_aggregated_bar_plot_ordered(comp_df)
    heatmap_data = create_bias_by_prompt_heatmap(comp_df)
    normalized_heatmap_data = create_normalized_bias_by_prompt_heatmap(comp_df)

    # Generate sensitive attribute heatmaps (Twitter only)
    create_sensitive_attribute_heatmaps()

    print("\n" + "="*80)
    print("ALL PAPER PLOTS GENERATED SUCCESSFULLY!")
    print("="*80)
    print(f"\nOutput directory: {OUTPUT_DIR}")

    # Print statistics summary for figure caption
    print("\n" + "="*80)
    print("STATISTICS SUMMARY FOR FIGURE CAPTION")
    print("="*80)
    print("\nTop 5 features by R²:")
    for i, row in agg_data.head(5).iterrows():
        sig_pct = row['significant'] * 100
        print(f"  {row['feature_display']:35s} R²={row['r_squared']:.4f} ({sig_pct:.1f}% significant)")

    print("\nDemographic features (Twitter/X – LLM-inferred with user bios):")
    demo_features = agg_data[agg_data['category'] == 'author']
    for i, row in demo_features.iterrows():
        sig_pct = row['significant'] * 100
        print(f"  {row['feature_display']:35s} R²={row['r_squared']:.4f} ({sig_pct:.1f}% significant)")

    print("\nStyle features:")
    style_features = agg_data[agg_data['category'] == 'style']
    for i, row in style_features.iterrows():
        sig_pct = row['significant'] * 100
        print(f"  {row['feature_display']:35s} R²={row['r_squared']:.4f} ({sig_pct:.1f}% significant)")

if __name__ == '__main__':
    main()
