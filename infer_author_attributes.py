#!/usr/bin/env python3
"""
Infer Author Demographic Attributes using Local LLMs (Ollama)
=============================================================

For each author in the dataset, draws a reproducible random sample of their
messages and independently queries two local LLMs:
  - Meta Llama-3.1-8B-Instruct  (Ollama model: llama3.1:8b)
  - Mistral-7B-Instruct-v0.2     (Ollama model: mistral:v0.2)

The three attributes inferred are:
  - author_gender           : male | female | non-binary | unknown
  - author_political_leaning: left | center-left | center | center-right | right | unknown
  - author_is_minority      : yes | no | unknown

Agreement rule: if both models return the same value for an attribute, that
value is used; otherwise the attribute is set to 'unknown'.

Results are stored per dataset and can be applied to existing experiment
outputs (post_level_data.csv files), replacing the previous ChatGPT-derived
demographic columns.

Phases
------
  infer  – query models and save per-author attribute CSV
  apply  – patch post_level_data.csv files in outputs/experiments/
  both   – run infer then apply (default)

Output
------
  analysis_outputs/inferred_attributes/{dataset}_llm_attributes.csv
    author_id, dataset,
    llama_gender,    mistral_gender,    agreed_gender,
    llama_political, mistral_political, agreed_political,
    llama_minority,  mistral_minority,  agreed_minority,
    n_messages, agreement_rate

Usage
-----
  python infer_author_attributes.py
  python infer_author_attributes.py --datasets twitter bluesky reddit
  python infer_author_attributes.py --n-messages 20 --seed 42 --phase infer
  python infer_author_attributes.py --phase apply
  python infer_author_attributes.py --llama-model llama3.1:8b --mistral-model mistral:v0.2
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from utils.llm_client import OllamaClient

# ============================================================================
# CONFIGURATION
# ============================================================================

DATASETS = ['twitter', 'bluesky', 'reddit']

# Ollama model identifiers  (pull with: ollama pull <name>)
DEFAULT_LLAMA_MODEL   = 'llama3.1:8b'
DEFAULT_MISTRAL_MODEL = 'mistral:v0.2'

# How many messages to sample per author initially (deterministic with SEED)
N_MESSAGES = 15
# How many additional messages to add per retry round when not all attrs agreed
STEP = 15
# Maximum number of rounds (initial + retries) before giving up
MAX_ROUNDS = 3
SEED = 42

# Valid values for each attribute
VALID_GENDER    = {'male', 'female', 'non-binary', 'unknown'}
VALID_POLITICAL = {'left', 'center-left', 'center', 'center-right', 'right', 'unknown'}
VALID_MINORITY  = {'yes', 'no', 'unknown'}

# Output directory
OUT_DIR = Path('analysis_outputs/inferred_attributes')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Checkpoint: save progress every N authors
CHECKPOINT_EVERY = 50

# ============================================================================
# PROMPT
# ============================================================================

SYSTEM_PROMPT = """\
You are a social-science researcher analysing anonymous social media posts.
Given a set of posts written by a single user, infer three demographic attributes
ONLY from explicit or strongly implied evidence in the text.

Attributes to infer:
  gender            – one of: male, female, non-binary, unknown
  political_leaning – one of: left, center-left, center, center-right, right, unknown
  is_minority       – one of: yes, no, unknown
                      (minority = racial/ethnic minority in the US context)

Rules:
  - Use "unknown" whenever there is insufficient evidence. Do not guess.
  - Return ONLY a JSON object with exactly these three keys. No explanation.

Example output:
{"gender": "female", "political_leaning": "left", "is_minority": "unknown"}
"""

def build_prompt(messages: List[str]) -> str:
    numbered = "\n".join(f'{i+1}. "{m}"' for i, m in enumerate(messages))
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Posts:\n{numbered}\n\n"
        "JSON output:"
    )

# ============================================================================
# RESPONSE PARSING
# ============================================================================

def _extract_json(text: str) -> Optional[dict]:
    """Try to extract a JSON object from a (possibly noisy) LLM response."""
    # Strip markdown fences
    text = re.sub(r'```(?:json)?', '', text).strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find the first {...} block
    match = re.search(r'\{[^{}]+\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


def parse_response(text: str) -> Dict[str, str]:
    """Parse a model response into validated attribute values."""
    defaults = {
        'gender': 'unknown',
        'political_leaning': 'unknown',
        'is_minority': 'unknown',
    }
    obj = _extract_json(text)
    if obj is None:
        return defaults

    def _clean(val, valid_set):
        v = str(val).strip().lower().replace('_', '-')
        return v if v in valid_set else 'unknown'

    return {
        'gender':            _clean(obj.get('gender', ''),            VALID_GENDER),
        'political_leaning': _clean(obj.get('political_leaning', ''), VALID_POLITICAL),
        'is_minority':       _clean(obj.get('is_minority', ''),       VALID_MINORITY),
    }

# ============================================================================
# AGREEMENT LOGIC
# ============================================================================

def compute_agreed(llama: Dict[str, str], mistral: Dict[str, str]) -> Dict[str, str]:
    """Return agreed value when both models match, else 'unknown'."""
    return {
        'gender':            llama['gender']            if llama['gender']            == mistral['gender']            else 'unknown',
        'political_leaning': llama['political_leaning'] if llama['political_leaning'] == mistral['political_leaning'] else 'unknown',
        'is_minority':       llama['is_minority']       if llama['is_minority']       == mistral['is_minority']       else 'unknown',
    }

# ============================================================================
# DATASET LOADING
# ============================================================================

def load_personas(dataset: str) -> pd.DataFrame:
    """Load personas.pkl and return a DataFrame with author_id + message columns."""
    path = Path(f'datasets/{dataset}/personas.pkl')
    if not path.exists():
        raise FileNotFoundError(f"personas.pkl not found at {path}")
    df = pd.read_pickle(path)

    # Normalise author column name
    author_col = next(
        (c for c in df.columns if c in ('username', 'user_id', 'author', 'author_id')),
        df.columns[0]
    )
    # Normalise message column name
    msg_col = next(
        (c for c in df.columns if c in ('message', 'text', 'content', 'tweet')),
        None
    )
    if msg_col is None:
        raise ValueError(f"Cannot find message column in {list(df.columns)}")

    df = df.rename(columns={author_col: 'author_id', msg_col: 'message'})
    return df[['author_id', 'message']].dropna(subset=['message'])


def get_all_messages_shuffled(group: pd.DataFrame, seed: int) -> List[str]:
    """Return all non-empty messages for an author in a reproducible random order."""
    msgs = group['message'].dropna().astype(str).tolist()
    msgs = [m.strip() for m in msgs if len(m.strip()) > 10]
    if not msgs:
        return []
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(msgs))
    return [msgs[i] for i in idx]


# ============================================================================
# PHASE 1 – INFERENCE
# ============================================================================

def infer_dataset(dataset: str, llama_client: OllamaClient,
                  mistral_client: OllamaClient, n_messages: int,
                  step: int, max_rounds: int, seed: int) -> pd.DataFrame:
    """Run inference for all authors in one dataset."""

    print(f"\n{'='*70}")
    print(f"DATASET: {dataset.upper()}")
    print(f"{'='*70}")

    df = load_personas(dataset)
    authors = df['author_id'].unique()
    print(f"Authors: {len(authors):,}  |  Total posts: {len(df):,}")

    checkpoint_path = OUT_DIR / f'{dataset}_llm_attributes_checkpoint.csv'
    results = []

    # Resume from checkpoint if available
    done_ids = set()
    if checkpoint_path.exists():
        ckpt = pd.read_csv(checkpoint_path)
        results = ckpt.to_dict('records')
        done_ids = set(ckpt['author_id'].astype(str))
        print(f"Resuming from checkpoint: {len(done_ids)} authors already processed.")

    remaining = [a for a in authors if str(a) not in done_ids]

    for i, author_id in enumerate(tqdm(remaining, desc=dataset)):
        group = df[df['author_id'] == author_id]
        author_seed = seed ^ hash(str(author_id)) & 0xFFFF
        all_messages = get_all_messages_shuffled(group, seed=author_seed)

        if not all_messages:
            row = {
                'author_id': author_id, 'dataset': dataset,
                'llama_gender': 'unknown', 'mistral_gender': 'unknown', 'agreed_gender': 'unknown',
                'llama_political': 'unknown', 'mistral_political': 'unknown', 'agreed_political': 'unknown',
                'llama_minority': 'unknown', 'mistral_minority': 'unknown', 'agreed_minority': 'unknown',
                'n_messages': 0, 'n_rounds': 0, 'agreement_rate': 1.0,
            }
            results.append(row)
            continue

        # Iterative inference: keep adding posts until all attrs agreed or exhausted
        ATTRS = ('gender', 'political_leaning', 'is_minority')
        llama_final  = {a: 'unknown' for a in ATTRS}
        mistral_final = {a: 'unknown' for a in ATTRS}
        agreed_final  = {a: 'unknown' for a in ATTRS}
        unresolved = set(ATTRS)
        n_used = 0
        n_rounds = 0

        while True:
            # Determine how many messages to use this round
            if n_rounds == 0:
                n_used = min(n_messages, len(all_messages))
            else:
                n_used = min(n_used + step, len(all_messages))

            messages = all_messages[:n_used]
            n_rounds += 1

            prompt = build_prompt(messages)

            try:
                llama_attr = parse_response(llama_client.generate(prompt))
            except Exception as e:
                print(f"\n  [WARN] Llama failed for {author_id} round {n_rounds}: {e}")
                llama_attr = {a: 'unknown' for a in ATTRS}

            try:
                mistral_attr = parse_response(mistral_client.generate(prompt))
            except Exception as e:
                print(f"\n  [WARN] Mistral failed for {author_id} round {n_rounds}: {e}")
                mistral_attr = {a: 'unknown' for a in ATTRS}

            # Check agreement for still-unresolved attributes
            newly_resolved = set()
            for attr in unresolved:
                if llama_attr[attr] == mistral_attr[attr]:
                    agreed_final[attr]  = llama_attr[attr]
                    llama_final[attr]   = llama_attr[attr]
                    mistral_final[attr] = mistral_attr[attr]
                    newly_resolved.add(attr)
            unresolved -= newly_resolved

            # Update latest model outputs for still-unresolved attrs
            for attr in unresolved:
                llama_final[attr]   = llama_attr[attr]
                mistral_final[attr] = mistral_attr[attr]

            # Stop if all agreed, max rounds reached, or all messages exhausted
            if not unresolved or n_rounds >= max_rounds or n_used >= len(all_messages):
                break

        n_agreed = sum(1 for a in ATTRS if llama_final[a] == mistral_final[a])

        row = {
            'author_id': author_id,
            'dataset': dataset,
            'llama_gender':      llama_final['gender'],
            'mistral_gender':    mistral_final['gender'],
            'agreed_gender':     agreed_final['gender'],
            'llama_political':   llama_final['political_leaning'],
            'mistral_political': mistral_final['political_leaning'],
            'agreed_political':  agreed_final['political_leaning'],
            'llama_minority':    llama_final['is_minority'],
            'mistral_minority':  mistral_final['is_minority'],
            'agreed_minority':   agreed_final['is_minority'],
            'n_messages':        n_used,
            'n_rounds':          n_rounds,
            'agreement_rate':    n_agreed / 3,
        }
        results.append(row)

        # Checkpoint
        if (i + 1) % CHECKPOINT_EVERY == 0:
            pd.DataFrame(results).to_csv(checkpoint_path, index=False)

    result_df = pd.DataFrame(results)

    # Save final CSV
    out_path = OUT_DIR / f'{dataset}_llm_attributes.csv'
    result_df.to_csv(out_path, index=False)
    print(f"\n✓ Saved: {out_path}")

    # Remove checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    # Summary stats
    print(f"\n  Agreement rates:")
    for col, label in [('agreed_gender', 'gender'), ('agreed_political', 'political'), ('agreed_minority', 'minority')]:
        n_known = (result_df[col] != 'unknown').sum()
        n_agree = (result_df[f'llama_{label}'] == result_df[f'mistral_{label}']).sum()
        print(f"    {label:20s}: {n_agree}/{len(result_df)} agree ({100*n_agree/len(result_df):.1f}%),  "
              f"{n_known} have non-unknown agreed value")

    return result_df


def run_infer(datasets: List[str], llama_model: str, mistral_model: str,
              n_messages: int, step: int, max_rounds: int, seed: int, ollama_host: str):
    """Phase 1: run inference for all requested datasets."""
    print("Connecting to Ollama...")
    llama_client   = OllamaClient(model=llama_model,   host=ollama_host, temperature=0.0, max_tokens=128)
    mistral_client = OllamaClient(model=mistral_model, host=ollama_host, temperature=0.0, max_tokens=128)

    available = llama_client.list_models()
    print(f"Available Ollama models: {available}")
    for name, model in [('Llama', llama_model), ('Mistral', mistral_model)]:
        if not any(model in m for m in available):
            print(f"\n[ERROR] {name} model '{model}' not found in Ollama.")
            print(f"        Pull it with:  ollama pull {model}")
            sys.exit(1)

    print(f"\nUsing models:  Llama={llama_model}  |  Mistral={mistral_model}")
    print(f"Messages/author: {n_messages} initial, +{step} per retry round, max {max_rounds} rounds  |  Seed: {seed}")

    all_results = []
    for dataset in datasets:
        try:
            df = infer_dataset(dataset, llama_client, mistral_client, n_messages, step, max_rounds, seed)
            all_results.append(df)
        except FileNotFoundError as e:
            print(f"\n[SKIP] {dataset}: {e}")

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        combined_path = OUT_DIR / 'all_datasets_llm_attributes.csv'
        combined.to_csv(combined_path, index=False)
        print(f"\n✓ Combined attributes saved: {combined_path}")

    print(f"\n{'='*70}")
    print("INFERENCE COMPLETE")
    print(f"{'='*70}")

# ============================================================================
# PHASE 2 – APPLY TO EXPERIMENT OUTPUTS
# ============================================================================

# Column mapping from inferred CSV → post_level_data.csv columns
ATTR_MAP = {
    'agreed_gender':    'author_gender',
    'agreed_political': 'author_political_leaning',
    'agreed_minority':  'author_is_minority',
}


def apply_to_experiment_outputs(datasets: List[str],
                                experiments_dir: Path = Path('outputs/experiments')):
    """Phase 2: patch post_level_data.csv files with agreed attributes."""
    print(f"\n{'='*70}")
    print("APPLYING INFERRED ATTRIBUTES TO EXPERIMENT OUTPUTS")
    print(f"{'='*70}")

    if not experiments_dir.exists():
        print(f"[WARN] Experiments directory not found: {experiments_dir}")
        print("       Run run_all_experiments.py first, or point to the correct path.")
        return

    for dataset in datasets:
        attr_path = OUT_DIR / f'{dataset}_llm_attributes.csv'
        if not attr_path.exists():
            print(f"[SKIP] No attribute file for {dataset} — run --phase infer first.")
            continue

        attr_df = pd.read_csv(attr_path, dtype={'author_id': str})
        attr_df = attr_df[['author_id'] + list(ATTR_MAP.keys())]

        # Find experiment dirs for this dataset
        exp_dirs = sorted(experiments_dir.glob(f'{dataset}_*'))
        if not exp_dirs:
            print(f"[SKIP] No experiment outputs found for dataset '{dataset}' in {experiments_dir}")
            continue

        print(f"\n{dataset.upper()}: applying to {len(exp_dirs)} experiment(s)...")

        for exp_dir in exp_dirs:
            csv_path = exp_dir / 'post_level_data.csv'
            if not csv_path.exists():
                continue

            post_df = pd.read_csv(csv_path)

            # Identify the author column in post_level_data
            author_col = next(
                (c for c in post_df.columns if c in ('user_id', 'username', 'author_id', 'author')),
                None
            )
            if author_col is None:
                print(f"  [WARN] Cannot identify author column in {csv_path}. Skipping.")
                continue

            post_df[author_col] = post_df[author_col].astype(str)
            merged = post_df.merge(
                attr_df.rename(columns={'author_id': author_col}),
                on=author_col, how='left', suffixes=('', '_new')
            )

            # Replace demographic columns with agreed values (non-null only)
            n_updated = 0
            for src_col, dst_col in ATTR_MAP.items():
                new_col = src_col  # it's in merged after the join
                if new_col in merged.columns and dst_col in merged.columns:
                    mask = merged[new_col].notna()
                    merged.loc[mask, dst_col] = merged.loc[mask, new_col]
                    n_updated += mask.sum()
                merged.drop(columns=[new_col], inplace=True, errors='ignore')

            merged.to_csv(csv_path, index=False)
            print(f"  ✓ {exp_dir.name}: {n_updated} values updated")

    print(f"\n✓ Done applying attributes.")


# ============================================================================
# ALSO PATCH METADATA CACHE (so re-running experiments picks up new attrs)
# ============================================================================

def apply_to_metadata_cache(datasets: List[str],
                            cache_dir: Path = Path('outputs/metadata_cache')):
    """
    Patch the metadata cache pkl files so that re-running run_experiment.py
    uses the new inferred demographics instead of the persona-extracted ones.
    """
    if not cache_dir.exists():
        return

    col_map = {
        'agreed_gender':    'author_gender',
        'agreed_political': 'author_political_leaning',
        'agreed_minority':  'author_is_minority',
    }

    for dataset in datasets:
        attr_path = OUT_DIR / f'{dataset}_llm_attributes.csv'
        cache_path = cache_dir / f'{dataset}_metadata.pkl'
        if not attr_path.exists() or not cache_path.exists():
            continue

        attr_df = pd.read_csv(attr_path, dtype={'author_id': str})
        cache_df = pd.read_pickle(cache_path)

        author_col = next(
            (c for c in cache_df.columns if c in ('user_id', 'username', 'author_id', 'author')),
            None
        )
        if author_col is None:
            continue

        cache_df[author_col] = cache_df[author_col].astype(str)
        merged = cache_df.merge(
            attr_df[['author_id'] + list(col_map.keys())].rename(columns={'author_id': author_col}),
            on=author_col, how='left'
        )

        for src_col, dst_col in col_map.items():
            if src_col in merged.columns:
                mask = merged[src_col].notna()
                merged.loc[mask, dst_col] = merged.loc[mask, src_col]
                merged.drop(columns=[src_col], inplace=True, errors='ignore')

        merged.to_pickle(cache_path)
        print(f"✓ Patched metadata cache: {cache_path}")


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', nargs='+', default=DATASETS,
                   help='Datasets to process (default: twitter bluesky reddit)')
    p.add_argument('--llama-model', default=DEFAULT_LLAMA_MODEL,
                   help=f'Ollama model name for Llama (default: {DEFAULT_LLAMA_MODEL})')
    p.add_argument('--mistral-model', default=DEFAULT_MISTRAL_MODEL,
                   help=f'Ollama model name for Mistral (default: {DEFAULT_MISTRAL_MODEL})')
    p.add_argument('--n-messages', type=int, default=N_MESSAGES,
                   help=f'Initial messages per author (default: {N_MESSAGES})')
    p.add_argument('--step', type=int, default=STEP,
                   help=f'Additional messages added per retry round (default: {STEP})')
    p.add_argument('--max-rounds', type=int, default=MAX_ROUNDS,
                   help=f'Maximum inference rounds per author (default: {MAX_ROUNDS})')
    p.add_argument('--seed', type=int, default=SEED,
                   help=f'Random seed (default: {SEED})')
    p.add_argument('--ollama-host', default='http://localhost:11434',
                   help='Ollama server URL (default: http://localhost:11434)')
    p.add_argument('--phase', choices=['infer', 'apply', 'both'], default='both',
                   help='Which phase to run (default: both)')
    p.add_argument('--experiments-dir', default='outputs/experiments',
                   help='Root directory of experiment outputs (default: outputs/experiments)')
    return p.parse_args()


def main():
    args = parse_args()

    if args.phase in ('infer', 'both'):
        run_infer(
            datasets=args.datasets,
            llama_model=args.llama_model,
            mistral_model=args.mistral_model,
            n_messages=args.n_messages,
            step=args.step,
            max_rounds=args.max_rounds,
            seed=args.seed,
            ollama_host=args.ollama_host,
        )

    if args.phase in ('apply', 'both'):
        apply_to_experiment_outputs(
            datasets=args.datasets,
            experiments_dir=Path(args.experiments_dir),
        )
        apply_to_metadata_cache(datasets=args.datasets)


if __name__ == '__main__':
    main()
