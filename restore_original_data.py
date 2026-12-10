"""Restore the six original study splits from the public Kaggle sources."""

import argparse
import hashlib
import io
import json
import os
import urllib.request
import zipfile

import pandas as pd


DATASETS = ('Cleveland', 'FHS', 'SAHeart')
SPLITS = ('train', 'test')


def read_json(directory, filename):
    """보관된 원본 데이터 명세 읽기"""

    with open(os.path.join(directory, filename), encoding='utf-8') as stream:
        return json.load(stream)


def source_bytes(spec, source_dir):
    """Kaggle 원본 CSV 확보 및 해시 검증"""

    filename = spec['csv_file']
    if os.path.basename(filename) != filename:
        raise ValueError('Expected a source CSV filename without a directory.')

    if source_dir:
        with open(os.path.join(source_dir, filename), 'rb') as stream:
            data = stream.read()
    else:
        prefix = 'https://www.kaggle.com/datasets/'
        if not spec['source_url'].startswith(prefix):
            raise ValueError('Expected a Kaggle dataset URL.')
        slug = spec['source_url'][len(prefix):]
        version = spec['kaggle_version']
        url = f'https://www.kaggle.com/api/v1/datasets/download/{slug}?datasetVersionNumber={version}'
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                archive = io.BytesIO(response.read())
            with zipfile.ZipFile(archive) as package:
                data = package.read(filename)
        except (OSError, zipfile.BadZipFile, KeyError) as error:
            raise RuntimeError(
                f'Cannot download {filename}. Download the listed Kaggle versions manually, '
                'extract their CSVs and pass their directory via --source_dir.'
            ) from error

    if hashlib.sha256(data).hexdigest() != spec['csv_sha256']:
        raise ValueError(f'Source checksum mismatch for {filename}. Check the version and original bytes.')
    return data


def prepare_source(dataset, spec, source_dir):
    """원본 행 번호를 유지하는 데이터셋별 전처리"""

    frame = pd.read_csv(io.BytesIO(source_bytes(spec, source_dir)))
    if len(frame) != spec['source_rows']:
        raise ValueError(f'Unexpected source row count for {dataset}.')

    if dataset == 'FHS':
        frame = frame.drop(columns='education').dropna()
    elif dataset == 'SAHeart':
        frame = frame.drop(columns='row.names')
        frame['famhist'] = frame['famhist'].map({'Absent': 0, 'Present': 1})
    return frame


def restore_files(archive, source_dir):
    """원본 행 대응표 기반 분할 데이터 복원 및 검증"""

    directory = os.path.join(archive, '01_Original_Data')
    sources = read_json(directory, 'source_versions.json')['datasets']
    manifest = read_json(directory, 'source_manifest.json')
    hashes = {item['file']: item['sha256'] for item in manifest['files']}
    mapping = pd.read_csv(os.path.join(directory, 'source_rows.csv'))
    if set(mapping.dataset) != set(DATASETS) or set(mapping.split) != set(SPLITS):
        raise ValueError('Unexpected dataset or split in source_rows.csv.')

    files = {}
    for dataset in DATASETS:
        frame = prepare_source(dataset, sources[dataset], source_dir)
        rows = mapping.loc[mapping.dataset == dataset]
        if sorted(rows.source_row) != frame.index.tolist():
            raise ValueError(f'Invalid source row mapping for {dataset}.')

        for split in SPLITS:
            ordered = rows.loc[rows.split == split].sort_values('split_row')
            if ordered.split_row.tolist() != list(range(len(ordered))):
                raise ValueError(f'Invalid split row positions for {dataset} {split}.')

            restored = frame.loc[ordered.source_row].copy()
            restored['type'] = 'original'
            restored['Set'] = split
            data = restored.to_csv(index=False, lineterminator='\n').encode('utf-8')
            filename = f'{dataset}_original_{split}.csv'
            if hashlib.sha256(data).hexdigest() != hashes[f'{dataset}/{filename}']:
                raise ValueError(f'Reconstructed checksum mismatch for {filename}.')
            files[os.path.join(dataset, filename)] = data
    return files


def main():
    """전체 파일 확인 후 일치하는 기존 파일 보존 및 누락 파일 저장"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, help='Extracted CAD_CTGAN_Data directory.')
    parser.add_argument('--output_path', required=True, help='Private directory for the reconstructed splits.')
    parser.add_argument('--source_dir', help='Read the three unmodified Kaggle CSVs here instead of downloading.')
    args = parser.parse_args()

    ## 기존 파일 충돌 확인
    files = restore_files(args.archive, args.source_dir)
    pending = {}
    for relative, data in files.items():
        path = os.path.join(args.output_path, relative)
        if os.path.exists(path):
            with open(path, 'rb') as stream:
                if stream.read() != data:
                    raise FileExistsError(f'Existing file differs. Choose another --output_path: {path}')
        else:
            pending[path] = data

    ## 검증된 원본 분할 파일 저장
    for path, data in pending.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'xb') as stream:
            stream.write(data)
    print(f'Verified {len(files)} split files. Created {len(pending)} in {args.output_path}.')


if __name__ == '__main__':
    main()
