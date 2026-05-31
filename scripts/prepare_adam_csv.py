"""
将 ADAM test.csv 扩展为 MuReD 20 列格式。
原始列映射：normal -> NORMAL，AMD -> ARMD；其余 18 列填 0。
用法：python scripts/prepare_adam_csv.py --adam_dir ./data/ADAM
"""
import argparse
import pandas as pd
from pathlib import Path

MURED_CLASSES = [
    'DR', 'NORMAL', 'MH', 'ODC', 'TSLN',
    'ARMD', 'DN', 'MYA', 'BRVO', 'ODP',
    'CRVO', 'CNV', 'RS', 'ODE', 'LS',
    'CSR', 'HTR', 'ASR', 'CRS', 'OTHER'
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adam_dir', default='./data/ADAM')
    args = parser.parse_args()

    csv_path = Path(args.adam_dir) / 'test.csv'
    df = pd.read_csv(csv_path)

    backup_path = Path(args.adam_dir) / 'test_original.csv'
    if not backup_path.exists():
        df.to_csv(backup_path, index=False)
        print(f'Backed up original to {backup_path}')

    rename_map = {}
    if 'normal' in df.columns:
        rename_map['normal'] = 'NORMAL'
    if 'AMD' in df.columns:
        rename_map['AMD'] = 'ARMD'
    df = df.rename(columns=rename_map)

    for cls in MURED_CLASSES:
        if cls not in df.columns:
            df[cls] = 0

    if 'id_code' not in df.columns:
        df = df.rename(columns={df.columns[0]: 'id_code'})

    output_cols = ['id_code'] + MURED_CLASSES
    df[output_cols].to_csv(csv_path, index=False)
    print(f'Saved extended CSV: {csv_path}')
    print(f'Rows: {len(df)}, Columns: {len(output_cols)}')
    print(f'NORMAL sum: {df["NORMAL"].sum()}, ARMD sum: {df["ARMD"].sum()}')


if __name__ == '__main__':
    main()
