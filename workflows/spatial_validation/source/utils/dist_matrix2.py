# utils/dist_matrix.py
import numpy as np
import pandas as pd

def load_band_mapping(csv_path: str) -> list[str]:
    """CSV with columns: band_index (1-based), class_code; last band is mask."""
    df = pd.read_csv(csv_path)
    df = df.sort_values("band_index")
    # drop the last band (mask)
    classes = df["class_code"].tolist()[:-1]
    # robust conversion: handle float strings '50.0', ints 50, strings 'mask' etc.
    result = []
    for c in classes:
        try:
            result.append(str(int(float(c))))
        except (ValueError, TypeError):
            result.append(str(c))
    return result

def load_distance_csv(path: str) -> pd.DataFrame:
    """
    Lädt eine symmetrische Distanzmatrix aus CSV.
    Erkennt automatisch ob Semikolon- oder Komma-separiert.
    """
    # auto-detect separator
    with open(path) as f:
        first_line = f.readline()
    sep = ';' if ';' in first_line else ','
    
    df = pd.read_csv(path, sep=sep, index_col=0)
    
    # Coerce zu numerisch
    df = df.apply(pd.to_numeric, errors="coerce")
    
    # Ensure string index/columns for matching
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    
    return df

def build_aligned_distance(dist_df: pd.DataFrame, class_order: list[str], normalize=False) -> pd.DataFrame:
    # compute current max off-diagonal among present entries
    A = dist_df.to_numpy(float)
    if A.size:
        m = ~np.eye(A.shape[0], dtype=bool)
        max_off = np.nanmax(A[m]) if m.any() else 1.0
    else:
        max_off = 1.0
    # start full matrix filled with max_off
    full = pd.DataFrame(max_off, index=class_order, columns=class_order, dtype=float)
    # write any known distances
    inter = sorted(set(class_order) & set(dist_df.index))
    full.loc[inter, inter] = np.maximum(dist_df.loc[inter, inter].values,
                                        dist_df.loc[inter, inter].values.T)
    # zero diagonal
    arr = full.to_numpy(copy=True)
    np.fill_diagonal(arr, 0.0)
    full.iloc[:, :] = arr   
    # optional normalization to [0,1]
    if normalize:
        maxv = full.values[~np.eye(len(full), dtype=bool)].max()
        if maxv > 0:
            full /= maxv
    return full
