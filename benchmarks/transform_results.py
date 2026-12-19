import argparse
import os
import uuid
import json
from datetime import datetime

import pandas as pd

_DESCRIPTOR_COMPILERS = frozenset({'load', 'load_masked', 'load_unmasked', 'descriptor'})


def is_intel_extension() -> bool:
    """Return True when running against the out-of-tree triton-intel extension."""
    try:
        from triton.backends.intel import native  # pylint: disable=import-outside-toplevel
        return not getattr(native, 'in_libtriton', True) and getattr(native, 'intel', None) is not None
    except ImportError:
        return False


def resolve_compiler(compiler: str) -> str:
    """Tag Triton compiler names with '-ext' when running on the out-of-tree extension."""
    if not is_intel_extension():
        return compiler
    if compiler == 'triton-ext' or compiler.startswith('triton-ext-') or compiler.endswith('-ext'):
        return compiler
    if compiler == 'triton':
        return 'triton-ext'
    if compiler.startswith('triton-'):
        suffix = compiler.removeprefix('triton-')
        return f'triton-ext-{suffix}'
    if compiler in _DESCRIPTOR_COMPILERS:
        return f'{compiler}-ext'
    return compiler


def extension_comment() -> str:
    """Return upstream core commit metadata for DB `comment` on out-of-tree runs."""
    if not is_intel_extension():
        return ''
    try:
        from triton_intel import _core_pin  # pylint: disable=import-outside-toplevel
    except ImportError:
        return ''
    core_commit = getattr(_core_pin, 'CORE_COMMIT', '')
    if core_commit:
        return f'upstream={core_commit[:12]}'
    core_version = getattr(_core_pin, 'CORE_VERSION', '')
    if core_version:
        return f'upstream={core_version}'[:200]
    return ''


def parse_args():
    parser = argparse.ArgumentParser(description='Parse MoE benchmark CSV')
    parser.add_argument('source', help='Path to the MoE benchmark CSV file')
    parser.add_argument('target', help='Path to output CSV file')
    params = parser.add_mutually_exclusive_group(required=True)
    params.add_argument('--param_cols', help='Names of parameter columns, separated by commas.')
    params.add_argument('--infer_param_cols', action='store_true',
                        help='Treat every column without "-", except datetime and run_counter, as a parameter.')
    parser.add_argument('--tag', help='Tag for the benchmark run', default='')
    parser.add_argument('--benchmark', help='moe-benchmark', required=True)
    parser.add_argument('--bgroup', help='Benchmark group', required=True)

    return parser.parse_args()


def infer_param_cols(csv_file_path):
    """Returns parameter columns of a raw `Mark.run` CSV: the ones that are not `<provider>-<metric>`."""
    columns = pd.read_csv(csv_file_path, nrows=0).columns
    return [c for c in columns if '-' not in c and c not in ('datetime', 'run_counter')]


def parse_csv(csv_file_path, tag, bench_group, benchmark, param_cols, extra_params=None):
    """Parse the benchmark CSV and extract performance metrics.

    `extra_params` (a dict) are added to the params of every row.
    """

    df = pd.read_csv(csv_file_path)

    run_uuid = uuid.uuid4().hex
    current_datetime = datetime.now().isoformat()

    def serialize_params(row):
        param2val = {}
        for p in param_cols:
            try:
                param2val[p] = int(row[p])
            except ValueError:
                param2val[p] = str(row[p])
        param2val.update(extra_params or {})
        return json.dumps(param2val)

    df['params'] = df.apply(serialize_params, axis=1)

    compilers = ['pytorch', 'triton', 'triton-td', 'sycl-tla', 'load', 'load_masked', 'load_unmasked', 'descriptor']

    dfs = []
    for compiler_name in compilers:
        for value_name in ['TFlops', 'GB/s', 'time_us', 'time_ms', 'ns_per_arg', 'cpu_mhz']:
            col = f'{compiler_name}-{value_name}'
            if col not in df.columns:
                continue
            # Filter out NaN values
            valid_rows = df[df[col].notna()].copy()
            if len(valid_rows) > 0:
                valid_rows['run_uuid'] = run_uuid
                valid_rows['ts'] = current_datetime
                valid_rows['benchmark_group'] = bench_group
                valid_rows['benchmark'] = benchmark
                valid_rows['compiler'] = resolve_compiler(compiler_name)
                # GB/s -> gbps
                valid_rows['value_name'] = value_name.lower().replace('/', 'p')
                valid_rows['value'] = valid_rows[col].astype(float)
                valid_rows['tag'] = tag

                result_df = valid_rows[[
                    'run_uuid', 'ts', 'benchmark_group', 'benchmark', 'compiler', 'value_name', 'value', 'params', 'tag'
                ]]
                dfs.append(result_df)

    # Concatenate all compiler results
    df_results = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    host_info = {
        n: os.getenv(n.upper(), default='')
        for n in [
            'libigc1_version',
            'level_zero_version',
            'gpu_device',
            'agama_version',
            'torch_version',
            'compiler_version',
            'benchmarking_method',
        ]
    }
    if not host_info['gpu_device']:
        raise RuntimeError('Could not find GPU device description, was `capture-hw-details.sh` called?')

    for name, val in host_info.items():
        df_results[name] = val
    comment = extension_comment()
    if comment:
        df_results['comment'] = comment

    print(f'DataFrame shape: {df_results.shape}')

    return df_results


def main():
    args = parse_args()
    if not os.path.exists(args.source):
        raise ValueError(f'Error: CSV file {args.source} not found')

    param_cols = infer_param_cols(args.source) if args.infer_param_cols else args.param_cols.split(',')
    df_results = parse_csv(args.source, args.tag, args.bgroup, args.benchmark, param_cols)
    df_results.to_csv(args.target, index=False)


if __name__ == '__main__':
    main()
