"""Export the archived manuscript's prepared inputs; never copies raw data files."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time

from common import ROOT, clean_audit, make_zip, verify_inputs, write_checksums, write_json
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from gpace.data import load_gpace_data
from gpace.g2f import load_g2f_2024_data
from gpace.splits import make_outer_split, final_external_sets

def save_dataset(data, folder, input_hashes):
    folder.mkdir(parents=True, exist_ok=False)
    records = data.records.copy()
    records.insert(0, 'row_index', records.index.to_numpy(dtype=int))
    records.to_csv(folder / 'records.csv', index=False)
    np.savez_compressed(folder / 'genotypes.npz',
                        values=data.genotype_matrix,
                        genotype_ids=np.asarray(data.genotype_ids, dtype=str),
                        marker_names=np.asarray(data.marker_names, dtype=str))
    np.savez_compressed(folder / 'environment_sequences.npz',
                        values=data.environment_sequences,
                        environment_ids=np.asarray(data.environment_ids, dtype=str),
                        feature_names=np.asarray(data.environment_feature_names, dtype=str),
                        lengths=data.environment_sequence_lengths)
    write_json(folder / 'data_audit.json', clean_audit(data.audit))
    write_json(folder / 'source_file_sha256.json', input_hashes)
    # Validate bytes and alignment before declaring the exported data complete.
    for name, expected in [('genotypes.npz', data.genotype_matrix),
                           ('environment_sequences.npz', data.environment_sequences)]:
        with np.load(folder / name, allow_pickle=False) as saved:
            np.testing.assert_allclose(saved['values'], expected, equal_nan=True)
    for key, count in [('genotype_index', len(data.genotype_ids)),
                       ('environment_index', len(data.environment_ids))]:
        if key not in records or not records[key].between(0, count - 1).all():
            raise ValueError(f'Invalid alignment: {key}')
    if not records['record_id'].is_unique:
        raise ValueError('record_id must be unique')

def role_frame(data, indices, protocol, role, split):
    frame = data.records.loc[indices, ['record_id', 'Experiment', 'Variety_ID']].copy()
    frame.insert(0, 'row_index', frame.index.to_numpy(dtype=int))
    frame['protocol'], frame['role'], frame['split'] = protocol, role, split
    return frame

def copy_contents(source, destination):
    """Copy bytes only: shared/NTFS mounts may reject chmod and utime."""
    source, destination = Path(source), Path(destination)
    if source.is_dir():
        destination.mkdir(parents=True, exist_ok=True)
        for child in sorted(source.iterdir()):
            if child.name != '__pycache__':
                copy_contents(child, destination / child.name)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

def validate_existing_export(out, selected):
    expected_hashes = json.loads((ROOT / 'configs/expected_input_sha256.json').read_text())
    for dataset in selected:
        folder = out / dataset.upper()
        required = ['records.csv', 'genotypes.npz', 'environment_sequences.npz',
                    'split_assignments.csv', 'data_audit.json', 'source_file_sha256.json']
        if dataset == 'ng':
            required += ['genotype_partitions.csv', 'environment_partitions.csv']
        for name in required:
            if not (folder / name).is_file():
                raise FileNotFoundError(f'Cannot finish packaging: missing {folder / name}')
        hashes = json.loads((folder / 'source_file_sha256.json').read_text())
        if hashes != expected_hashes[dataset]:
            raise ValueError(f'{dataset}: source hashes differ from manuscript inputs')
        records = pd.read_csv(folder / 'records.csv', dtype={'record_id': str, 'Experiment': str, 'Variety_ID': str})
        if not records.record_id.is_unique or not np.array_equal(records.row_index, np.arange(len(records))):
            raise ValueError(f'{dataset}: invalid record IDs or row indices')
        with np.load(folder / 'genotypes.npz', allow_pickle=False) as a:
            shape = a['values'].shape
            identifiers = a['genotype_ids']
            expected_shape = (302, 41722) if dataset == 'ng' else (5899, 2425)
            if shape != expected_shape:
                raise ValueError(f'{dataset}: genotype dimensions differ from manuscript: {shape}')
            if shape != (len(identifiers), len(a['marker_names'])) or len(set(identifiers)) != len(identifiers):
                raise ValueError(f'{dataset}: inconsistent genotype matrix axes')
            gi = records.genotype_index.to_numpy(dtype=int)
            if not records.genotype_index.between(0, len(identifiers) - 1).all():
                raise ValueError(f'{dataset}: genotype indices out of range')
            if not np.array_equal(identifiers[gi], records.Variety_ID.to_numpy(dtype=str)):
                raise ValueError(f'{dataset}: genotype identifiers do not align with records')
        with np.load(folder / 'environment_sequences.npz', allow_pickle=False) as a:
            shape = a['values'].shape
            identifiers = a['environment_ids']
            channels = 23 if dataset == 'ng' else 10
            expected_environments = 37 if dataset == 'ng' else 244
            if len(identifiers) != expected_environments:
                raise ValueError(f'{dataset}: environment count differs from manuscript')
            if shape != (len(identifiers), 100, channels) or len(a['feature_names']) != channels:
                raise ValueError(f'{dataset}: wrong daily tensor dimensions')
            if len(a['lengths']) != len(identifiers) or len(set(identifiers)) != len(identifiers):
                raise ValueError(f'{dataset}: inconsistent environment axes')
            ei = records.environment_index.to_numpy(dtype=int)
            if not records.environment_index.between(0, len(identifiers) - 1).all():
                raise ValueError(f'{dataset}: environment indices out of range')
            if not np.array_equal(identifiers[ei], records.Experiment.to_numpy(dtype=str)):
                raise ValueError(f'{dataset}: environment identifiers do not align with records')
        roles = pd.read_csv(folder / 'split_assignments.csv', dtype={'record_id': str, 'Experiment': str, 'Variety_ID': str})
        if not roles.row_index.between(0, len(records) - 1).all():
            raise ValueError(f'{dataset}: split row indices out of range')
        for column in ['record_id', 'Experiment', 'Variety_ID']:
            if not np.array_equal(records.iloc[roles.row_index.to_numpy(int)][column].to_numpy(), roles[column].to_numpy()):
                raise ValueError(f'{dataset}: split identifiers do not align: {column}')
        if roles.duplicated(['protocol', 'split', 'row_index']).any():
            raise ValueError(f'{dataset}: overlapping roles within an evaluation split')
        if dataset == 'ng':
            cv = roles.loc[roles.protocol.eq('supplied_cv')]
            if set(cv['split']) != set(range(1, 11)):
                raise ValueError('NG: expected all ten supplied partitions')
            expected = {'train': 4000, 'cv0': 1000, 'cv1': 920, 'cv00': 230}
            for split, frame in cv.groupby('split'):
                if frame.role.value_counts().to_dict() != expected:
                    raise ValueError(f'NG: unexpected counts in split {split}')
            external = roles.loc[roles.protocol.eq('external')]
            if external.role.value_counts().to_dict() != {'train': 6150, 'external_g_ne': 383, 'external_ng_ne': 224}:
                raise ValueError('NG: external cohort counts differ from manuscript')
            if len(records) != 6757 or roles.row_index.nunique() != len(records):
                raise ValueError('NG: exported records differ from manuscript')
        elif (roles.role.value_counts().to_dict() != {'train': 78139, 'test_2024': 9486} or
              len(records) != 87625 or
              roles.row_index.nunique() != len(records)):
            raise ValueError('G2F: historical/test roles or 2024 test count differ from manuscript')
        print(f'[VALIDATED] {dataset}: existing input arrays, record alignment and evaluation splits', flush=True)

def finalize_release(out, selected):
    if out.with_suffix('.zip').exists():
        raise FileExistsError(f'An archive already exists; refusing to overwrite: {out.with_suffix(".zip")}')
    validate_existing_export(out, selected)
    copy_contents(ROOT / 'configs', out / 'configs')
    copy_contents(ROOT / 'src/gpace', out / 'src/gpace')
    for name in ['export_processed.py', 'common.py', 'BUNDLE_PROVENANCE.json', 'DATA_DICTIONARY.md']:
        copy_contents(ROOT / name, out / name)
    reference = out / 'reference_predictions'
    reference.mkdir(exist_ok=True)
    for d in selected:
        name = 'ng_gpace_predictions.csv.gz' if d == 'ng' else 'g2f_combined_predictions.csv.gz'
        copy_contents(ROOT / 'reference_predictions' / name, reference / name)
    copy_contents(ROOT / 'DATA_DICTIONARY.md', out / 'README.md')
    write_json(out / 'release_manifest.json', {'status': 'complete', 'datasets': selected,
               'sequence_length': 100, 'raw_files_included': False,
               'contains_trained_models_or_full_crossfit_caches': False,
               'reference_predictions': 'Archived manuscript predictions, not outputs from the new timing run.'})
    write_checksums(out)
    archive = make_zip(out)
    print(f'PUBLIC_DATA_PACKAGE={archive}', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ng-data-dir', default=None)
    parser.add_argument('--g2f-data-dir', default=None)
    parser.add_argument('--dataset', choices=['both', 'ng', 'g2f'], default='both')
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--package-existing', metavar='DIRECTORY', default=None,
                        help='Validate and package already exported inputs; no raw-data read or re-export.')
    args = parser.parse_args()
    selected = ['ng', 'g2f'] if args.dataset == 'both' else [args.dataset]
    if args.package_existing:
        if args.output_dir:
            parser.error('--output-dir cannot be combined with --package-existing')
        existing = Path(args.package_existing).resolve()
        if not existing.is_dir() or existing == ROOT:
            parser.error('--package-existing must point to an exported release directory')
        finalize_release(existing, selected)
        return
    for name in selected:
        if not getattr(args, name + '_data_dir'):
            parser.error(f'Provide --{name}-data-dir for a fresh export')
    out = Path(args.output_dir) if args.output_dir else ROOT / 'outputs' / ('processed_release_' + time.strftime('%Y%m%d_%H%M%S'))
    out = out.resolve()
    if out.exists() or out.with_suffix('.zip').exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    # Check both input versions first, before writing a partial export.
    hashes = {d: verify_inputs(getattr(args, d + '_data_dir'), d) for d in selected}
    out.mkdir(parents=True)
    for dataset in selected:
        print(f'[EXPORT] {dataset}: loading original inputs', flush=True)
        if dataset == 'ng':
            data = load_gpace_data(args.ng_data_dir, sequence_length=100)
            save_dataset(data, out / 'NG', hashes[dataset])
            data.genotype_partitions.to_csv(out / 'NG/genotype_partitions.csv', index=False)
            data.environment_partitions.to_csv(out / 'NG/environment_partitions.csv', index=False)
            roles = []
            for split in range(1, 11):
                task = make_outer_split(data, split)
                roles.append(role_frame(data, task.train, 'supplied_cv', 'train', split))
                for role, indices in task.evaluation_sets().items():
                    roles.append(role_frame(data, indices, 'supplied_cv', role, split))
            train = data.records.index[data.records.scenario.eq('cross_validation')].to_numpy(int)
            roles.append(role_frame(data, train, 'external', 'train', 0))
            for role, indices in final_external_sets(data).items():
                roles.append(role_frame(data, indices, 'external', role, 0))
            pd.concat(roles, ignore_index=True).to_csv(out / 'NG/split_assignments.csv', index=False)
        else:
            prepared = load_g2f_2024_data(args.g2f_data_dir, sequence_length=100)
            data = prepared.data
            if len(prepared.external_indices) != 9486:
                raise ValueError('G2F external record count differs from manuscript')
            save_dataset(data, out / 'G2F', hashes[dataset])
            pd.concat([role_frame(data, prepared.training_indices, 'historical_to_2024', 'train', 0),
                       role_frame(data, prepared.external_indices, 'historical_to_2024', 'test_2024', 0)],
                      ignore_index=True).to_csv(out / 'G2F/split_assignments.csv', index=False)
            del prepared
        print(f'[EXPORTED] {dataset}: {len(data.records)} records, {data.genotype_matrix.shape} genotype matrix, {data.environment_sequences.shape} daily tensor', flush=True)
        del data
        gc.collect()
    finalize_release(out, selected)

if __name__ == '__main__':
    main()
