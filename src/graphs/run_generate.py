"""
GNN graph generation for case1 and case2.

Writes graphs to {output_root}/case{N}/{config}_{num_edges}/ from the source data
in data/dataset/case{N}/ and the reference DBs in data/metabolite_db/. Generates
the 5 configs used by the experiments (embedding_topk, random_topk, pathway_topk,
reaction_topk, correlation_topk); mst_topk variants are intentionally not used.

final_input_df.parquet is reused as-is from data/dataset/case{N}/ -- this stage
does not regenerate it from RAG results (see src/rag/build_final_input_df.py).

Run from the MetaboLLM repo root (so the relative data/ paths resolve):
    PYTHONPATH=src python src/graphs/run_generate.py --case 1
    PYTHONPATH=src python src/graphs/run_generate.py --case 2

Embedding mode (embedding_topk) needs the `rag` package (src/rag/) on the path
for PubMedBERT; the other four modes run standalone.
"""

import argparse
import sys

from generate_graphs import CASE_SPECS, GraphGenerator

# Configs actually used by these experiments (no mst_topk variants).
#
# use_random_graph=True on the pathway/reaction/correlation configs is not about
# randomness: those methods never consult the similarity matrix, so the flag is
# what skips the PubMedBERT load. Only embedding_topk needs the RAG stage.
CONFIG_SPECS = {
    'embedding_topk': dict(
        method='topk', use_random_graph=False, membership_path=None,
        desc='Embedding-based similarity + TopK edge selection'),
    'random_topk': dict(
        method='topk', use_random_graph=True, membership_path=None,
        desc='Random similarity + TopK edge selection (baseline)'),
    'pathway_topk': dict(
        method='pathway', use_random_graph=True,
        membership_path='data/metabolite_db/combined_pathways.parquet',
        desc='Pathway membership edges'),
    'reaction_topk': dict(
        method='reaction', use_random_graph=True,
        membership_path='data/metabolite_db/combined_reactions.parquet',
        desc='Reaction membership edges'),
    'correlation_topk': dict(
        method='correlation', use_random_graph=True, membership_path=None,
        desc='Correlation edges from the node input values (|corr| similarity)'),
}

ALL_CONFIGS = list(CONFIG_SPECS)

# Per-case source paths and the edge counts each experiment uses.
CASE_SOURCES = {
    1: dict(
        data_path='data/dataset/case1/final_input_df.parquet',
        spec_kwargs=dict(
            metabolite_path='data/dataset/case1/metabolite_df.parquet',
            covariate_path='data/dataset/case1/covariate.parquet',
        ),
        default_num_edges=[100, 200, 300, 400, 500],
    ),
    2: dict(
        data_path='data/dataset/case2/final_input_df.parquet',
        spec_kwargs=dict(
            metabolite_path='data/dataset/case2/case2_metabolite_df.parquet',
            sample_sheet_path='data/dataset/case2/s_MTBLS136.txt',
        ),
        # NOTE: case2 reaction membership yields only 501 possible undirected
        # edges, so integer num_edges must be <= 501 ('full' = 501).
        default_num_edges=[100],
    ),
}

RANDOM_STATE = 42


def generate_one(case: int, config: str, num_edges, output_dir: str = None):
    """Generate one (case, config, num_edges) graph bundle.

    A fresh GraphGenerator is built per call on purpose: the random similarity
    matrix is drawn under a *global* np.random.seed(random_state), so reusing a
    generator or reordering configs would silently change random_topk edges.
    """
    cfg = CONFIG_SPECS[config]
    src = CASE_SOURCES[case]

    print("\n" + "=" * 70)
    print(f"case{case} - {config}: {cfg['desc']}")
    print("=" * 70)

    generator_kwargs = dict(
        data_path=src['data_path'],
        use_random_graph=cfg['use_random_graph'],
        random_state=RANDOM_STATE,
    )
    if not cfg['use_random_graph']:
        from rag.config import RAGConfig  # lazy: only embedding mode needs the RAG stage
        generator_kwargs['config'] = RAGConfig()

    generator = GraphGenerator(**generator_kwargs)
    spec = CASE_SPECS[case](**src['spec_kwargs'])

    return generator.prepare_gnn_data(
        spec,
        num_edges=num_edges,
        method=cfg['method'],
        membership_path=cfg['membership_path'],
        output_dir=output_dir,
    )


def print_gnn_data_summary(gnn_data: dict, label: str):
    print(f"\n{label} - Tensor Summary:")
    print(f"  edge_index: {gnn_data['edge_index'].shape}, dtype={gnn_data['edge_index'].dtype}")
    print(f"  node_input: {gnn_data['node_input'].shape}, dtype={gnn_data['node_input'].dtype}")
    print(f"  covariates: {gnn_data['covariates'].shape}, dtype={gnn_data['covariates'].dtype}")
    print(f"  outcome: {gnn_data['outcome'].shape}, dtype={gnn_data['outcome'].dtype}")


def run_case(case: int, num_edges_list=None, configs='all', output_root: str = 'data/graphs'):
    """
    Run selected configurations for one case across one or more edge counts.
    Output folders: {output_root}/case{case}/{config}_{num_edges}/
    """
    if case not in CASE_SOURCES:
        raise ValueError(f"Unknown case: {case}. Valid: {sorted(CASE_SOURCES)}")

    if num_edges_list is None:
        num_edges_list = CASE_SOURCES[case]['default_num_edges']

    if configs in (None, 'all'):
        selected = list(ALL_CONFIGS)
    else:
        selected = list(configs)
        unknown = [c for c in selected if c not in CONFIG_SPECS]
        if unknown:
            raise ValueError(f"Unknown config(s): {unknown}. Valid: {ALL_CONFIGS}")

    print("\n" + "=" * 70)
    print(" " * 18 + f"GNN GRAPH GENERATION - CASE{case}")
    print("=" * 70)
    print(f"Edge counts: {num_edges_list}")
    print(f"Selected configs ({len(selected)}): {selected}")
    print(f"Output root: {output_root}")
    print("=" * 70)

    all_results = {}
    for num_edges in num_edges_list:
        results = {}
        for cfg in selected:
            output_dir = f'{output_root}/case{case}/{cfg}_{num_edges}'
            results[cfg] = generate_one(case, cfg, num_edges, output_dir)
            print_gnn_data_summary(results[cfg], f"edges={num_edges} ({cfg})")
        all_results[num_edges] = results

    print("\n" + "=" * 70)
    print(f"GNN Graph Generation Complete! (case{case})")
    print("=" * 70)
    for num_edges in num_edges_list:
        for cfg in selected:
            print(f"  - {output_root}/case{case}/{cfg}_{num_edges}/")
    print("=" * 70 + "\n")
    return all_results


def _parse_num_edges(value: str):
    """Accept an integer edge count or the literal 'full' (membership methods)."""
    if value == 'full':
        return 'full'
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--num-edges takes integers or 'full', got '{value}'")


def main():
    parser = argparse.ArgumentParser(
        description="Generate GNN graph tensors for case1 / case2.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--case', type=int, choices=[1, 2], required=True,
                        help="Case study to generate.")
    parser.add_argument('--num-edges', type=_parse_num_edges, nargs='+', default=None,
                        help="Edge counts (ints) or 'full'. Default: case1 -> 100..500, case2 -> 100.")
    parser.add_argument('--configs', nargs='+', default='all',
                        help=f"Configs to run. Default: all ({', '.join(ALL_CONFIGS)}).")
    parser.add_argument('--output-root', default='data/graphs',
                        help="Root for outputs (default: data/graphs). Point elsewhere to "
                             "generate without touching the checked-in graphs.")
    args = parser.parse_args()

    try:
        return run_case(
            case=args.case,
            num_edges_list=args.num_edges,
            configs=args.configs,
            output_root=args.output_root,
        )
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
