'''
Analysis tools for the output of a Glycographer simulation.

These functions mostly operate on data contained within a VolMap or
GlycanDockEnsemble instance and do not require PyRosetta to execute.
'''

import numpy as np
import pandas as pd
from scipy import ndimage

# seaborn / matplotlib are imported lazily inside the plotting functions so
# that importing this module (for map_stats, standardize_favorability,
# find_hotspots, ...) stays lightweight -- map.py and dock.py depend on it.

# ------------- GlycanDockEnsemble Analysis ------------- #
def pairwise_rmsd(coords, block_size=1024):
    '''
    All-vs-all in-place RMSD between poses that share one atom ordering.

    "In-place" means no superposition: docking decoys are already expressed in
    the fixed receptor frame, so where the ligand sits is the signal. Two poses
    with the same conformation in different pockets must come out far apart,
    which a fitted RMSD (MDAnalysis/RDKit defaults) would hide. This is the
    same quantity PyMOL's rms_cur reports, computed for every pair at once.

    Uses the Gram-matrix identity |a - b|^2 = |a|^2 + |b|^2 - 2 a.b on the
    flattened (n, 3 * n_atoms) coordinates in float64, after subtracting the
    per-coordinate mean (a common shift leaves every pairwise distance
    unchanged but avoids cancellation error for nearby poses). Rows are
    computed in blocks so peak temporary memory is block_size x n doubles.

    Parameters
    ----------
    coords : array-like, (n_poses, n_atoms, 3)
        E.g. GlycanDockEnsemble.ligand_coordinates().
    block_size : int
        Rows per block.

    Returns
    -------
    np.ndarray, (n_poses, n_poses) float32, in Angstroms. The result is n^2
    floats: ~100 MB for 5000 poses, ~1.6 GB for 20000.
    '''
    X = np.asarray(coords, dtype=np.float64)
    n, n_atoms = X.shape[0], X.shape[1]
    X = X.reshape(n, -1)
    X = X - X.mean(axis=0)
    sq = np.einsum('ij,ij->i', X, X)

    D = np.empty((n, n), dtype=np.float32)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        d2 = sq[start:stop, None] + sq[None, :] - 2.0 * (X[start:stop] @ X.T)
        np.maximum(d2, 0.0, out=d2)
        D[start:stop] = np.sqrt(d2 / n_atoms)
    np.fill_diagonal(D, 0.0)
    return D


def _gromos_clusters(adj, min_cluster_size, tiebreak):
    '''
    Neighbor-count (GROMOS / Daura et al.) clustering on a boolean
    within-cutoff matrix. Repeatedly takes the unassigned pose with the most
    unassigned neighbors as a center, assigns it and those neighbors to a new
    cluster, and removes them. Stops once the largest remaining neighborhood
    is below min_cluster_size, so undersized clusters are never formed.
    Ties go to the pose with the lowest `tiebreak` (better score).

    Returns (labels, centers): 0-based cluster label per pose (-1 =
    unclustered) and the center pose index of each cluster. Clusters come out
    largest first.
    '''
    n = adj.shape[0]
    labels = np.full(n, -1, dtype=np.int64)
    remaining = np.ones(n, dtype=bool)
    counts = adj.sum(axis=1, dtype=np.int64)    # neighbors incl. self
    centers = []
    while remaining.any():
        avail = np.where(remaining, counts, -1)
        top = avail.max()
        if top < min_cluster_size:
            break
        cand = np.flatnonzero(avail == top)
        center = cand[np.argmin(tiebreak[cand])]
        members = np.flatnonzero(remaining & adj[center])
        labels[members] = len(centers)
        centers.append(center)
        remaining[members] = False
        # Keep counts as "remaining neighbors" without recounting everything.
        counts -= adj[members].sum(axis=0, dtype=np.int64)
    return labels, np.asarray(centers, dtype=np.int64)


def _leader_clusters(adj, min_cluster_size, order):
    '''
    Leader-follower clustering on a boolean within-cutoff matrix. Poses are
    visited in `order`; each joins the first existing leader within the
    cutoff, or becomes a new leader. Clusters smaller than min_cluster_size
    are discarded afterwards (inherent to this algorithm) and the survivors
    are renumbered largest first.

    Returns (labels, centers) as in _gromos_clusters.
    '''
    n = adj.shape[0]
    labels = np.full(n, -1, dtype=np.int64)
    leaders = []
    for i in order:
        if leaders:
            hits = adj[i, leaders]
            if hits.any():
                labels[i] = int(np.argmax(hits))
                continue
        labels[i] = len(leaders)
        leaders.append(i)

    sizes = np.bincount(labels, minlength=len(leaders))
    keep = np.flatnonzero(sizes >= min_cluster_size)
    keep = keep[np.argsort(-sizes[keep], kind='stable')]
    remap = np.full(len(leaders), -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    return remap[labels], np.asarray(leaders, dtype=np.int64)[keep]


def cluster_ensemble_poses(ensemble, rmsd_cutoff=2.0, min_cluster_size=6,
                           method='gromos', score_name='interaction_energy',
                           heavy_only=True, rmsd_matrix=None,
                           leader_order='score'):
    '''
    Cluster the docked ligand poses of a GlycanDockEnsemble by pairwise
    in-place RMSD and write the assignments into ensemble.scoredata.

    Works on the in-memory coordinates (ensemble.ligand_coordinates()), so no
    ensemble PDB has to be written first. Intended for full-glycoligand runs;
    probe ensembles are mapped volumetrically instead.

    Methods
    -------
    'gromos' (default)
        Neighbor-count clustering (GROMOS / Daura et al.): the most populated
        neighborhood becomes cluster 1, then repeat on what is left. It is
        deterministic, independent of pose order, and stops once no
        neighborhood reaches min_cluster_size, so small clusters are never
        built. Cluster centers are the most-sampled pose of each basin, which
        is the convergence signal to compare against score and native RMSD.
    'leader'
        Leader-follower, as previously implemented in
        GlycanDockEnsemble.cluster_poses, but vectorized. Result depends on
        visiting order (see leader_order); undersized clusters are dropped
        afterwards.

    Parameters
    ----------
    ensemble : GlycanDockEnsemble
        Must have scoredata; row f of scoredata corresponds to coordinate
        frame f.
    rmsd_cutoff : float
        Two poses are neighbors if their ligand RMSD is <= this (Angstroms).
    min_cluster_size : int
        Minimum number of poses (including the center) for a cluster.
    method : {'gromos', 'leader'}
    score_name : str
        scoredata column used to break center ties (gromos), order leaders
        (leader_order='score'), and summarize clusters. Lower is better.
    heavy_only : bool
        Compute RMSD over heavy atoms only (default True).
    rmsd_matrix : np.ndarray, optional
        Precomputed pairwise_rmsd() output, to reuse across cutoffs or for
        other analyses (e.g. an RMSD-vs-score-difference plot).
    leader_order : {'score', 'input'}
        Visiting order for method='leader'. 'score' makes the best-scoring
        poses leaders first; 'input' reproduces the old file-order behavior.

    Returns
    -------
    pd.DataFrame
        The cluster summary from summarize_clusters(). ensemble.scoredata
        gains, in place:
          cluster_id             nullable Int64, 1 = largest; <NA> if the pose
                                 is in no cluster
          cluster_center         bool, True for each cluster's center pose
          cluster_rmsd_to_center RMSD to its cluster center (NaN if
                                 unclustered)
    '''
    sd = ensemble.scoredata
    if sd is None:
        raise ValueError('Ensemble has no scoredata; build it with '
                         'GlycanDockEnsemble.from_poses or from_files first.')

    if rmsd_matrix is None:
        rmsd_matrix = pairwise_rmsd(
            ensemble.ligand_coordinates(heavy_only=heavy_only))
    n = rmsd_matrix.shape[0]
    if n != len(sd):
        raise ValueError(f'{n} coordinate frames but {len(sd)} scoredata '
                         f'rows; they must correspond one to one.')

    if score_name in sd.columns:
        score = pd.to_numeric(sd[score_name], errors='coerce').to_numpy(float)
    else:
        score = np.full(n, np.nan)
    # Missing scores sort last when ranking poses.
    rank_key = np.where(np.isnan(score), np.inf, score)

    adj = rmsd_matrix <= rmsd_cutoff
    adj &= adj.T  # guard against float asymmetry exactly at the cutoff

    if method == 'gromos':
        labels, centers = _gromos_clusters(adj, min_cluster_size, rank_key)
    elif method == 'leader':
        if leader_order == 'score':
            order = np.argsort(rank_key, kind='stable')
        elif leader_order == 'input':
            order = np.arange(n)
        else:
            raise ValueError(f"Unknown leader_order {leader_order!r}; choose "
                             "'score' or 'input'.")
        labels, centers = _leader_clusters(adj, min_cluster_size, order)
    else:
        raise ValueError(f"Unknown method {method!r}; choose 'gromos' or "
                         "'leader'.")

    clustered = labels >= 0
    is_center = np.zeros(n, dtype=bool)
    is_center[centers] = True
    to_center = np.full(n, np.nan)
    idx = np.flatnonzero(clustered)
    to_center[idx] = rmsd_matrix[idx, centers[labels[idx]]]

    sd['cluster_id'] = pd.Series(labels + 1, index=sd.index,
                                 dtype='Int64').where(clustered)
    sd['cluster_center'] = is_center
    sd['cluster_rmsd_to_center'] = to_center

    summary = summarize_clusters(sd, score_name=score_name)
    summary.attrs.update(method=method, rmsd_cutoff=rmsd_cutoff,
                         min_cluster_size=min_cluster_size,
                         heavy_only=heavy_only, n_poses=n,
                         n_clustered=int(clustered.sum()))
    return summary


def summarize_clusters(scoredata, score_name='interaction_energy',
                       rmsd_names=('heavy_Lrmsd', 'ref_rmsd', 'ref_rmsd_fit')):
    '''
    One row per pose cluster, built from the cluster_id / cluster_center
    columns written by cluster_ensemble_poses (so it also works on a reloaded
    scores CSV).

    Columns: cluster_id, size, fraction (of all poses), center_model,
    best_model, then center_/best_/mean_/median_/std_<score_name>. For each
    column in rmsd_names that scoredata has values for, adds center_/min_/
    median_<name>, which shows whether each cluster sits at the known binding
    pose. GlycanDock fills heavy_Lrmsd when the run used --native;
    rmsd_to_reference fills ref_rmsd / ref_rmsd_fit for any reference PDB.
    '''
    if 'cluster_id' not in scoredata.columns:
        raise ValueError('scoredata has no cluster_id column; run '
                         'cluster_ensemble_poses first.')

    n_total = len(scoredata)
    sd = scoredata[scoredata['cluster_id'].notna()]
    if score_name in sd.columns:
        score = pd.to_numeric(sd[score_name], errors='coerce')
    else:
        score = pd.Series(np.nan, index=sd.index)
    rmsds = {}
    for name in rmsd_names:
        if name in sd.columns:
            vals = pd.to_numeric(sd[name], errors='coerce')
            if vals.notna().any():
                rmsds[name] = vals

    rows = []
    for cid, grp in sd.groupby('cluster_id', sort=True):
        s = score.loc[grp.index]
        if 'cluster_center' in grp.columns:
            centers = grp.index[grp['cluster_center'].astype(bool)]
        else:
            centers = grp.index[:0]
        center = centers[0] if len(centers) else None
        best = s.idxmin() if s.notna().any() else None
        row = {
            'cluster_id': int(cid),
            'size': len(grp),
            'fraction': len(grp) / n_total,
            'center_model': center,
            'best_model': best,
            f'center_{score_name}': s.get(center, np.nan),
            f'best_{score_name}': s.min(),
            f'mean_{score_name}': s.mean(),
            f'median_{score_name}': s.median(),
            f'std_{score_name}': s.std(),
        }
        for name, vals in rmsds.items():
            r = vals.loc[grp.index]
            row[f'center_{name}'] = r.get(center, np.nan)
            row[f'min_{name}'] = r.min()
            row[f'median_{name}'] = r.median()
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_docking_funnel(scoredata, score_name='interaction_energy', rmsd_col='ring_Lrmsd', near_native=2.0, top_n=(1, 5, 10)):
    '''
    Take the scoredata of a docking run and output decoy, cluster,
    and near-native metrics against a known crystal pose.
    '''
    if 'model_num' in scoredata.columns:   # read without index_col
        scoredata = scoredata.set_index('model_num')
    summary = summarize_clusters(scoredata, score_name=score_name, rmsd_names=(rmsd_col,))
    ranked = scoredata.sort_values(score_name)
    near = scoredata[rmsd_col] < near_native

    metrics = {
    'near-native poses': f'{near.sum()} / {len(scoredata)} ({near.mean():.1%})',
    'best-scoring pose': (f'model {ranked.index[0]}: {ranked[score_name].iloc[0]:.2f} REU, '
                          f'{ranked[rmsd_col].iloc[0]:.2f} A'),
    'lowest-RMSD pose': (f'model {scoredata[rmsd_col].idxmin()}: {scoredata[rmsd_col].min():.2f} A, '
                         f'{scoredata.loc[scoredata[rmsd_col].idxmin(), score_name]:.2f} REU'),
    }
    for n in top_n:
        metrics[f'N{n} near-native'] = f'{(ranked[rmsd_col].iloc[:n] < near_native).sum()} / {n}'

    center_rmsd = f'center_{rmsd_col}'
    median_score = f'median_{score_name}'
    for label, row in [('most populated cluster', summary.iloc[0]),
                    ('best median-score cluster', summary.loc[summary[median_score].idxmin()]),
                    ('cluster nearest native', summary.loc[summary[center_rmsd].idxmin()])]:
        metrics[label] = (f'C{int(row.cluster_id)}: {int(row["size"])} poses, center '
                        f'{row[center_rmsd]:.2f} A, median {row[median_score]:.2f} REU')

    return pd.Series(metrics, name='value').to_frame()


def pick_highlight_clusters(summary, rmsd_col='ring_Lrmsd', highlight=None,
                            n=3):
    '''
    Choose which clusters get the n palette colors (colors.CLUSTER_COLORS),
    in slot order. Pass the same list to the funnel plot, write_cluster_pdbs
    (clusters=) and vis.load_cluster_pdbs (highlight=) so each cluster keeps
    one color across the plot and the structure.

    highlight=None picks the two most populated clusters plus the cluster
    whose center is nearest the native (center_<rmsd_col> in summary, from
    summarize_clusters). An explicit list is truncated to n.
    '''
    if highlight is not None:
        return [int(c) for c in list(highlight)[:n]]
    picks = [int(c) for c in summary.nsmallest(n - 1, 'cluster_id').cluster_id]
    center_rmsd = f'center_{rmsd_col}'
    if center_rmsd in summary.columns and summary[center_rmsd].notna().any():
        nearest = int(summary.loc[summary[center_rmsd].idxmin(), 'cluster_id'])
        if nearest not in picks:
            picks.append(nearest)
    return picks[:n]


def cluster_representatives(scoredata, n=10, by='center', clusters=None,
                            score_name='interaction_energy'):
    '''
    Pick the poses that represent each cluster, from the columns written by
    cluster_ensemble_poses.

    Parameters
    ----------
    scoredata : pd.DataFrame
        Indexed by model_num, with cluster_id / cluster_center /
        cluster_rmsd_to_center columns.
    n : int or None
        Poses per cluster; None keeps every member.
    by : {'center', 'score'}
        'center' (default): the poses nearest the cluster center, center
        first. Shows what the basin looks like structurally.
        'score': the best-scoring poses, so you see what the score function
        favors inside the basin. The center pose is always kept as well (it
        is appended if it is not already among the top n), so every file
        holds the cluster's reference geometry.
    clusters : list of int, optional
        cluster_id values to include. Default: all.
    score_name : str
        Score used for by='score'; lower is better.

    Returns
    -------
    pd.DataFrame
        The selected scoredata rows, ordered by cluster_id then rank, with a
        'cluster_rank' column (1 = first pose in that cluster's selection).
    '''
    if 'cluster_id' not in scoredata.columns:
        raise ValueError('scoredata has no cluster_id column; run '
                         'cluster_ensemble_poses first.')
    if by not in ('center', 'score'):
        raise ValueError(f"Unknown by {by!r}; choose 'center' or 'score'.")

    sd = scoredata[scoredata['cluster_id'].notna()]
    if clusters is not None:
        sd = sd[sd['cluster_id'].isin(list(clusters))]

    picked = []
    for _, grp in sd.groupby('cluster_id', sort=True):
        if by == 'center':
            key = pd.to_numeric(grp['cluster_rmsd_to_center'], errors='coerce')
        else:
            key = pd.to_numeric(grp[score_name], errors='coerce')
        top = grp.loc[key.sort_values(kind='stable', na_position='last').index]
        if n is not None:
            centers = top[top['cluster_center'].astype(bool)]
            top = top.head(n)
            missing = centers.index.difference(top.index)
            if len(missing):
                top = pd.concat([top, centers.loc[missing]])
        top = top.assign(cluster_rank=np.arange(1, len(top) + 1))
        picked.append(top)

    if not picked:
        return sd.iloc[:0].assign(cluster_rank=pd.Series(dtype=int))
    return pd.concat(picked)


def write_cluster_pdbs(ensemble, outdir='.', n=10, by='center', clusters=None,
                       score_name='interaction_energy', prefix=None,
                       rmsd_name='heavy_Lrmsd'):
    '''
    Write each cluster's representative ligand poses to its own multimodel
    PDB: <outdir>/<prefix>_cluster_<id>.pdb.

    Each MODEL record carries the pose's model_num (traceable to
    scoredata), the B-factor column holds the pose's score (in PyMOL:
    `spectrum b, blue_white_red` colors by score within and across files),
    and a REMARK table at the top lists every model with its score, RMSD to
    the cluster center, and native RMSD if present. Ligand only -- load the
    receptor once alongside.

    Parameters
    ----------
    ensemble : GlycanDockEnsemble
        Clustered (scoredata has cluster_id) and holding structure, from
        from_poses or from_files(ensemble_pdb=..., scores_csv=...).
    outdir : str
    n, by, clusters, score_name
        Passed to cluster_representatives. n=None writes every member.
    prefix : str, optional
        Filename prefix. Defaults to ensemble.run_id.
    rmsd_name : str
        Native-RMSD column listed in the REMARK table when present.

    Returns
    -------
    dict : {cluster_id: path}
    '''
    import os

    reps = cluster_representatives(ensemble.scoredata, n=n, by=by,
                                   clusters=clusters, score_name=score_name)
    prefix = prefix or ensemble.run_id or 'ensemble'
    os.makedirs(outdir, exist_ok=True)

    cols = [score_name, 'cluster_rmsd_to_center']
    if rmsd_name in reps.columns:
        cols.append(rmsd_name)
    width = max(len(str(int(reps['cluster_id'].max()))), 2) if len(reps) else 2

    written = {}
    for cid, grp in reps.groupby('cluster_id', sort=True):
        vals = grp[cols].apply(pd.to_numeric, errors='coerce')
        remarks = [f'cluster {int(cid)}: {len(grp)} poses selected by {by}; '
                   f'B-factor = {score_name}',
                   'model_num  center  ' + '  '.join(cols)]
        for m, row in vals.iterrows():
            flag = '*' if bool(grp.at[m, 'cluster_center']) else ' '
            remarks.append(f'{m:>9}  {flag:>6}  ' + '  '.join(
                f'{row[c]:>{len(c)}.3f}' for c in cols))
        path = os.path.join(outdir, f'{prefix}_cluster_{int(cid):0{width}d}.pdb')
        ensemble.to_pdb(path, models=grp.index, bfactors=vals[score_name],
                        remarks=remarks)
        written[int(cid)] = path
    return written


def _kabsch_rmsd(mobile, ref):
    '''
    Minimum RMSD of each mobile frame onto a single reference after optimal
    rotation and translation (Kabsch), vectorized over frames.

    mobile : (n_frames, n_atoms, 3); ref : (n_atoms, 3). Returns (n_frames,).
    '''
    P = mobile - mobile.mean(axis=1, keepdims=True)
    Q = ref - ref.mean(axis=0)
    H = np.einsum('fai,aj->fij', P, Q)               # (n_frames, 3, 3)
    U, S, Vt = np.linalg.svd(H)
    # Flip the smallest singular value where the best fit would be a reflection.
    d = np.sign(np.linalg.det(np.einsum('fij,fjk->fik', U, Vt)))
    S[:, 2] *= d
    e0 = (P ** 2).sum(axis=(1, 2)) + (Q ** 2).sum()
    msd = np.maximum(e0 - 2.0 * S.sum(axis=1), 0.0) / ref.shape[0]
    return np.sqrt(msd)


def rmsd_to_reference(ensemble, reference_pdb, column=None, superimpose=False,
                      reference_selection=None, match='resid',
                      allow_missing=False, heavy_only=True):
    '''
    RMSD of every docked ligand pose to a ligand pose from any reference PDB
    (e.g. a crystal structure of a probe or glycan bound to the receptor),
    written into ensemble.scoredata.

    This complements the native-relative scores GlycanDock writes itself
    (heavy_/ring_ Lrmsd and Srmsd), for references that were not passed as
    --native: probe runs, alternate literature sites, other crystal forms.

    Atoms are paired by identity, not by file order, so the reference may
    contain extra atoms (receptor, waters, hydrogens) or list atoms in a
    different order. Coordinates must already be in the docked receptor
    frame for the in-place RMSD to mean anything.

    Parameters
    ----------
    ensemble : GlycanDockEnsemble
    reference_pdb : str
        Structure containing the reference ligand pose.
    column : str, optional
        scoredata column to write. Defaults to 'ref_rmsd', or
        'ref_rmsd_fit' when superimpose=True.
    superimpose : bool
        False (default): in-place RMSD, no fitting -- like GlycanDock's
        Lrmsd, it measures whether the pose is in the right place. True:
        RMSD after optimally superimposing each pose onto the reference --
        like Srmsd, it measures only whether the conformation is right.
    reference_selection : str, optional
        MDAnalysis selection for the ligand in reference_pdb. Defaults to the
        ensemble's ligand chain (chainID X) if the reference has one,
        otherwise every atom in the file.
    match : {'resid', 'order'}
        How residues are paired. 'resid': by residue number + atom name
        (numbering must agree). 'order': by order of appearance + atom name,
        for references whose residues are numbered differently but listed in
        the same order.
    allow_missing : bool
        If False (default), raise when any atom fails to pair, listing them.
        If True, compute over the atoms that do pair and warn about the rest
        (e.g. a reducing-end O1 present in only one structure).
    heavy_only : bool
        Use heavy atoms only (default True).

    Returns
    -------
    pd.Series of RMSDs indexed like scoredata. attrs['n_atoms'] is the number
    of paired atoms.
    '''
    import warnings
    import MDAnalysis as mda

    sd = ensemble.scoredata
    if sd is None:
        raise ValueError('Ensemble has no scoredata; build it with '
                         'GlycanDockEnsemble.from_poses or from_files first.')
    if column is None:
        column = 'ref_rmsd_fit' if superimpose else 'ref_rmsd'

    # Reference ligand atoms.
    u = mda.Universe(reference_pdb)
    if reference_selection is None:
        lig_chain = ensemble._lig_chain_id
        try:
            ref = u.select_atoms(f'chainID {lig_chain}')
        except Exception:
            ref = u.atoms[:0]
        if len(ref) == 0:
            ref = u.atoms
    else:
        ref = u.select_atoms(reference_selection)
    if len(ref) == 0:
        raise ValueError(f'No reference atoms selected from {reference_pdb}.')
    try:
        ref_elements = np.asarray(ref.elements)
    except (AttributeError, mda.exceptions.NoDataError):
        ref_elements = None
    if heavy_only:
        ref = ref[~ensemble._hydrogen_mask(ref.names, ref_elements)]

    # Docked ligand atoms, aligned with ligand_coordinates().
    lig = ensemble.ligand_atoms(heavy_only=heavy_only)

    def keys(resids, names):
        resids = np.asarray(resids)
        if match == 'resid':
            res_key = resids
        elif match == 'order':
            _, first = np.unique(resids, return_index=True)
            rank = {r: i for i, r in enumerate(resids[np.sort(first)])}
            res_key = np.array([rank[r] for r in resids])
        else:
            raise ValueError(f"Unknown match {match!r}; choose 'resid' or "
                             "'order'.")
        return [(int(r), str(n).strip()) for r, n in zip(res_key, names)]

    lig_keys = keys(lig['resid'], lig['name'])
    ref_keys = keys(ref.resids, ref.names)

    ref_index = {}
    dup = set()
    for i, k in enumerate(ref_keys):
        if k in ref_index:
            dup.add(k)      # e.g. alternate locations; keep the first
        else:
            ref_index[k] = i
    if dup:
        warnings.warn(f'{len(dup)} duplicate reference atom(s) (alternate '
                      f'locations?) -- using the first of each: '
                      f'{sorted(dup)[:10]}')

    lig_idx = [i for i, k in enumerate(lig_keys) if k in ref_index]
    ref_idx = [ref_index[lig_keys[i]] for i in lig_idx]
    lig_only = sorted(set(lig_keys) - set(ref_index))
    ref_only = sorted(set(ref_index) - set(lig_keys))

    key_desc = '(resid, name)' if match == 'resid' else '(residue order, name)'
    if not lig_idx:
        raise ValueError(
            f'No ligand atoms paired with {reference_pdb} by {key_desc}. '
            f"Check reference_selection, or try match='order' if the "
            f'residue numbering differs.')
    if lig_only or ref_only:
        msg = (f'{len(lig_only)} docked-ligand atom(s) and {len(ref_only)} '
               f'reference atom(s) did not pair by {key_desc}. '
               f'Docked only: {lig_only[:10]}; reference only: '
               f'{ref_only[:10]}.')
        if not allow_missing:
            raise ValueError(msg + ' Pass allow_missing=True to use the '
                             f'{len(lig_idx)} paired atoms, or try '
                             f"match='order' if residues are renumbered.")
        warnings.warn(msg + f' Using the {len(lig_idx)} paired atoms.')

    X = ensemble.ligand_coordinates(heavy_only=heavy_only)[:, lig_idx]
    if X.shape[0] != len(sd):
        raise ValueError(f'{X.shape[0]} coordinate frames but {len(sd)} '
                         f'scoredata rows; they must correspond one to one.')
    X = X.astype(np.float64)
    R = ref.positions[ref_idx].astype(np.float64)

    if superimpose:
        vals = _kabsch_rmsd(X, R)
    else:
        vals = np.sqrt(((X - R) ** 2).sum(axis=2).mean(axis=1))

    sd[column] = vals
    out = sd[column].copy()
    out.attrs.update(n_atoms=len(lig_idx), reference=reference_pdb,
                     superimpose=superimpose)
    return out


# ----------------- VolMap Analysis ----------------- #
def map_stats(volmap, occupied_only=True):
    '''
    Distribution statistics of a volume map, computed directly from the voxel
    array in numpy (ground truth).

    Prefer this over PyMOL's cmd.get_volume_histogram, whose reported bounds are
    histogram bin edges rather than true min/max and therefore disagree with the
    values seen at map load. Empty voxels carry a sentinel of 0.0; with
    occupied_only=True (the default) they are excluded so the mean/std describe
    the actual sampled field rather than being diluted toward zero.

    Parameters
    ----------
    volmap : VolMap or np.ndarray
        A VolMap (its .values are used) or a raw flat/3D value array.
    occupied_only : bool
        Exclude exactly-zero (empty) voxels from the statistics.

    Returns
    -------
    dict
        {'min', 'max', 'mean', 'std', 'n_occupied', 'n_voxels'}. The min/max/
        mean/std are None when there are no qualifying voxels.
    '''
    values = np.asarray(getattr(volmap, 'values', volmap), dtype=float).ravel()
    n_voxels = values.size

    sample = values[values != 0.0] if occupied_only else values
    if sample.size == 0:
        return {'min': None, 'max': None, 'mean': None, 'std': None,
                'n_occupied': 0, 'n_voxels': n_voxels}

    return {
        'min': float(np.min(sample)),
        'max': float(np.max(sample)),
        'mean': float(np.mean(sample)),
        'std': float(np.std(sample)),
        'n_occupied': int(np.count_nonzero(values != 0.0)),
        'n_voxels': n_voxels,
    }


def standardize_favorability(values, method='percentile'):
    '''
    Map raw energies (favorable = negative) to a per-distribution favorability
    score in which higher = more favorable, so values can be compared *across*
    probes/ensembles whose absolute REU ranges differ.

    Why: raw REU is the right scale for absolute-depth questions (is this
    location bindable), but for cross-probe comparison (which probe is
    unusually good here, how selective is a site) it is biased -- a larger or
    charged fragment has systematically deeper interaction energies everywhere.
    Standardizing each probe against its *own* distribution removes that offset,
    so the score means "favorable relative to this probe" rather than "deep in
    absolute REU". This is the input the best_probe / support / selectivity
    consensus reductions should use; keep raw REU for consensus_min/mean.

    Only favorable (negative) values carry signal; non-negative values (the
    0.0 empty sentinel and any positive residue) map to 0.0.

    method
      'percentile' (default): favorability percentile in (0, 1] over the
          favorable values, 1 = most favorable in this distribution. Robust,
          nonparametric, and directly interpretable as "top X% for this probe"
          -- which is what makes a support-count threshold comparable across
          probes.
      'robust': (depth - median)/(1.4826*MAD) over favorable values; a signed,
          outlier-resistant z-score of favorability.
      'minmax': depth linearly scaled to [0, 1] between the least and most
          favorable value (the legacy scale_inteng behavior; outlier-sensitive).

    Returns an array shaped like ``values``.
    '''
    v = np.asarray(values, dtype=float)
    out = np.zeros_like(v)
    fav_mask = v < 0
    if not fav_mask.any():
        return out
    depth = -v[fav_mask]                       # positive favorability

    if method == 'percentile':
        from scipy.stats import rankdata
        r = rankdata(depth, method='average')
        out[fav_mask] = r / r.max()            # (0, 1], 1 = most favorable
    elif method == 'robust':
        med = np.median(depth)
        mad = np.median(np.abs(depth - med)) or 1.0
        out[fav_mask] = (depth - med) / (1.4826 * mad)
    elif method == 'minmax':
        lo, hi = depth.min(), depth.max()
        out[fav_mask] = (depth - lo) / (hi - lo) if hi > lo else 1.0
    else:
        raise ValueError(f"Unknown method {method!r}; choose 'percentile', "
                         "'robust', or 'minmax'.")
    return out


def _favorable_field(volmap, smooth_sigma=None):
    '''
    Return the 3D voxel field prepared for contouring / segmentation.

    Empty voxels carry a 0.0 sentinel and favorable binding is negative, so the
    field is used as-is (thresholds are negative). Optional Gaussian smoothing
    makes isosurfaces and segment boundaries less jagged; note it pulls edge
    voxels toward the 0 background and so slightly shrinks features, which is
    fine for display but keep sigma small (~0.5-1.0 voxel) for detection.
    '''
    field = np.asarray(volmap._values_3d, dtype=float)
    if smooth_sigma:
        field = ndimage.gaussian_filter(field, sigma=smooth_sigma)
    return field


def component_sweep(volmap, levels=None, n_sweep=60, min_voxels=3,
                    smooth_sigma=None):
    '''
    Count distinct favorable components as a function of contour level.

    Sweeps candidate (negative) levels and, at each, thresholds the map
    (value < level) and labels connected voxel blobs, counting those with at
    least ``min_voxels`` voxels. As the level rises from the map minimum the
    count grows (more distinct hotspots resolve) then falls (neighboring
    hotspots merge -- the "bleeding" you see as diamonds-within-diamonds). The
    level at peak count is the most a contour can be raised while keeping sites
    separate, and is what the 'components' mode of choose_contour_levels uses as
    its upper bound.

    Returns
    -------
    (levels, counts) : two np.ndarrays of equal length.
    '''
    field = _favorable_field(volmap, smooth_sigma)
    fav = field[field < 0]
    if fav.size == 0:
        return np.array([]), np.array([])

    if levels is None:
        # Sweep from the deepest voxel up to the 60th percentile of favorable
        # values -- merging almost always happens well below the median.
        lo = float(fav.min())
        hi = float(np.percentile(fav, 60))
        levels = np.linspace(lo, hi, n_sweep)

    counts = np.empty(len(levels), dtype=int)
    for i, lv in enumerate(levels):
        labels, n = ndimage.label(field < lv)
        if n == 0:
            counts[i] = 0
            continue
        sizes = np.bincount(labels.ravel())[1:]  # drop background (label 0)
        counts[i] = int(np.count_nonzero(sizes >= min_voxels))
    return np.asarray(levels), counts


def choose_contour_levels(volmap, n=4, mode='absolute', step=1.0,
                          quantiles=(0.001, 0.005, 0.02, 0.05),
                          min_gap=0.5, smooth_sigma=None,
                          return_quantiles=False):
    '''
    Choose isocontour levels for a favorable (negative) volume map.

    Modes
    -----
    'absolute' (default)
        Tail-anchored: start at the map minimum and step up by ``step`` REU
        (e.g. -20, -19, -18, ...). Matches the by-hand method and keeps levels
        on a shared absolute scale, so contours are directly comparable across
        probes.
    'quantile'
        Levels at tail-hugging quantiles of the favorable-voxel distribution
        (default the deepest 0.1-5%). Self-normalizing, so it adapts to maps of
        very different depth without re-picking ``step``; not comparable in
        absolute REU across probes.
    'components'
        Data-driven anti-bleed: use component_sweep to find the level where the
        most distinct hotspots resolve, then place ``n`` levels between the map
        minimum and that level. Automatically avoids the range where sites merge.

    ``min_gap`` drops levels closer than that many REU to the previous kept
    level, preventing nested shells within a voxel. Levels are returned most
    negative (deepest) first.

    With ``return_quantiles=True``, returns ``(levels, qs)`` instead, where
    ``qs[i]`` is the quantile that produced ``levels[i]`` in 'quantile' mode
    (after min_gap filtering, so the pairing stays exact) and None otherwise.
    '''
    field = _favorable_field(volmap, smooth_sigma)
    fav = field[field < 0]
    if fav.size == 0:
        return ([], []) if return_quantiles else []

    lo = float(fav.min())
    qs = [None] * n
    if mode == 'absolute':
        raw = lo + np.arange(n) * step
    elif mode == 'quantile':
        qs = [float(q) for q in list(quantiles)[:n]]
        raw = np.quantile(fav, qs)
    elif mode == 'components':
        levels, counts = component_sweep(volmap, min_voxels=3,
                                         smooth_sigma=smooth_sigma)
        if counts.size == 0 or counts.max() == 0:
            raw = np.linspace(lo, float(np.percentile(fav, 30)), n)
        else:
            l_peak = float(levels[int(np.argmax(counts))])
            raw = np.linspace(lo, l_peak, n)
    else:
        raise ValueError(f"Unknown mode {mode!r}; choose 'absolute', "
                         "'quantile', or 'components'.")

    # Keep only favorable levels, ascending (deepest first), spaced by min_gap.
    # Sort (level, quantile) pairs together so each kept level keeps its q.
    pairs = sorted(zip(np.asarray(raw, dtype=float).tolist(), qs),
                   key=lambda p: p[0])
    kept, kept_q = [], []
    for lv, q in pairs:
        if lv >= 0:
            continue
        if not kept or abs(lv - kept[-1]) >= min_gap:
            kept.append(float(lv))
            kept_q.append(q)
    return (kept, kept_q) if return_quantiles else kept


_HOTSPOT_COLS = ['rank', 'label_id', 'peak_value', 'mean_value', 'depth', 'mass',
                 'persistence', 'n_voxels', 'volume_A3', 'x', 'y', 'z',
                 'cx', 'cy', 'cz']

# Face-connectivity (6-neighbour) offsets for the persistence sweep.
_NEIGHBOR_OFFSETS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                     (0, -1, 0), (0, 0, 1), (0, 0, -1))


def _voxel_size(volmap):
    '''Isotropic voxel edge length from a VolMap's spacing.'''
    return (volmap.spacing[0][0]
            if isinstance(volmap.spacing[0], (list, np.ndarray))
            else float(volmap.spacing))


def _minima_persistence(field, mask, return_merge=False):
    '''
    Topological persistence of the local minima of a favorable field.

    Sweeps the favorable voxels (``mask``) from most favorable (most negative
    ``field``) upward with a union-find, growing one basin per local minimum.
    When a voxel bridges two basins the *shallower* one (smaller depth) dies,
    and its persistence is fixed at (its own depth - the depth at the merge
    saddle). This is 0-D persistent homology of the sublevel sets: it measures
    how deep a minimum is before it merges into a more favorable neighbor --
    i.e. the contour-depth interval over which it survives as a *separate*
    site.

    Depth here is favorability = -field (positive, larger = more favorable).

    What persistence is and is not good for here
    --------------------------------------------
    Persistence answers "is this a site of its own, or a dimple on the flank of
    a deeper one". That makes it the right criterion for *segmentation* (see
    find_hotspots, which merges basins below a persistence threshold). It is
    NOT a good significance score on these maps, and validation shows it is the
    worst of the candidates tried: a Boltzmann probe map is sparse (only voxels
    a pose touched are occupied), so a one-pose island that touches nothing
    else never merges and is handed its *full* depth as persistence, while the
    many minima inside a real, densely sampled binding site merge into each
    other almost immediately and are handed very little. Ranking by persistence
    therefore promotes undersampled noise and demotes the sites.

    Returns
    -------
    (seeds, persistence, depth[, merged_into])
        seeds : (K, 3) int array, one seed voxel index per local minimum.
        persistence : (K,) float, depth-until-merge of each minimum.
        depth : (K,) float, the seed's own favorability (-field at the seed).
        merged_into : (K,) int, only with return_merge=True -- the index of the
            basin this one merged into, or -1 if it never merged.
    '''
    fav = -np.asarray(field, dtype=float)          # favorable -> positive depth
    coords = np.argwhere(mask)
    if coords.shape[0] == 0:
        out = (np.empty((0, 3), int), np.empty(0), np.empty(0))
        return out + (np.empty(0, int),) if return_merge else out

    order = np.argsort(-fav[mask])                 # deepest first
    coords = coords[order]
    vals = fav[mask][order]
    shape = field.shape

    comp = np.full(shape, -1, dtype=np.int64)      # component id per voxel
    parent, birth, seed = [], [], []               # union-find state per root
    persistence, merged = {}, {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (i, j, k), v in zip(coords, vals):
        roots = set()
        for di, dj, dk in _NEIGHBOR_OFFSETS:
            ni, nj, nk = i + di, j + dj, k + dk
            if (0 <= ni < shape[0] and 0 <= nj < shape[1]
                    and 0 <= nk < shape[2] and comp[ni, nj, nk] != -1):
                roots.add(find(int(comp[ni, nj, nk])))
        if not roots:                              # new local minimum is born
            cid = len(parent)
            parent.append(cid); birth.append(v); seed.append((i, j, k))
            comp[i, j, k] = cid
        else:                                      # join / merge basins
            survivor = max(roots, key=lambda r: birth[r])
            comp[i, j, k] = survivor
            for r in roots:
                if r != survivor:
                    persistence[r] = birth[r] - v  # shallower basin dies here
                    merged[r] = survivor
                    parent[r] = survivor

    n = len(parent)
    seeds = np.array(seed, dtype=int) if n else np.empty((0, 3), int)
    # Surviving basins never merged -> persist over their full depth.
    pers = np.array([persistence.get(r, birth[r]) for r in range(n)])
    depth = np.asarray(birth, dtype=float)
    if not return_merge:
        return seeds, pers, depth
    into = np.array([merged.get(r, -1) for r in range(n)], dtype=int)
    return seeds, pers, depth, into


def _merge_shallow_basins(persistence, merged_into, tau):
    '''
    Collapse every minimum whose persistence is below ``tau`` into the basin it
    merged into, transitively; return the surviving root index of each minimum.

    This is standard topological simplification of the watershed: the merge
    tree built by _minima_persistence is cut at height tau, so two minima end
    up in the same hotspot exactly when the ridge between them is shallower
    than tau. Shallow basins are processed first so chains resolve in one pass.
    '''
    n = len(persistence)
    root = np.arange(n)
    for r in np.argsort(persistence):
        if persistence[r] < tau and merged_into[r] >= 0:
            root[r] = merged_into[r]
    for r in range(n):                              # path compression
        x, guard = r, 0
        while root[x] != x and guard < n:
            x = root[x]; guard += 1
        root[r] = x
    return root


def find_hotspots(volmap, q=0.10, alpha=0.2, min_voxels=3, rank_by='mass',
                  level=None, top_n=None, min_persistence=None,
                  smooth_sigma=None, connectivity=1, return_labels=False):
    '''
    Segment a probe map into discrete, ranked binding hotspots.

    This is the quantitative replacement for reading isocontours by eye. The
    definition has four parts, each with a reason and each validated against
    the crystal complexes of 1o7v, 2hrl, the DC-SIGN tetramer and 1PMH (see
    `Glycographer Paper/analysis/hotspot-definition/`):

    1. **Threshold** -- a voxel is a candidate if its value is below the
       ``q``-quantile of the *same map's* occupied (value < 0) voxels; default
       q = 0.10, i.e. the deepest 10%. A per-probe quantile is the only
       probe-neutral threshold available: REF15 interaction energy carries a
       systematic offset with the probe's apolar-carbon content (~1.6 REU at
       the median, ~3.9 REU at the best pose for size-matched monosaccharides),
       so a shared absolute REU level silently applies a stricter cut to
       polyols than to fucose or GlcNAc. The usual 0.1-0.5% display contour is
       far too tight to *detect* with: validated sites routinely sit at
       1.4-2.2% of their own probe's distribution and simply vanish from the
       candidate list. Pass ``level`` to override with an absolute REU cut
       (not recommended across probes).

    2. **Segmentation** -- minima-seeded watershed inside the thresholded mask,
       followed by a persistence merge: two basins are the same hotspot when
       the ridge between them is shallower than ``tau``, with
       ``tau = alpha * (d_max - d_level)``, where d_max is the depth of the
       deepest voxel in the map and d_level the depth of the threshold. Scaling
       tau to the map's own contour-to-minimum range keeps it probe-neutral.
       Plain connected components at a loose contour bleed neighbouring sites
       into one blob whose deepest point can be 10-18 A from the real site; the
       unmerged watershed goes the other way and cuts a map into thousands of
       micro-basins. alpha ~ 0.1-0.3 is a broad plateau; 0.2 is the default.

    3. **Minimum size** -- basins smaller than ``min_voxels`` voxels are
       dropped (default 3, i.e. 3 A^3 at 1 A spacing). Deliberately permissive:
       a validated site can be as small as 8 voxels.

    4. **Ranking** -- by ``rank_by``, default ``'mass'``:
         mass        sum over the hotspot's voxels of (level - value), the
                     integrated depth below the contour. Because one pose
                     stamps roughly one heavy-atom count of voxels at its own
                     interaction energy, mass is approximately "how much
                     favorable energy density distinct poses deposited here",
                     which is what the by-hand "biggest, darkest blob" reading
                     was reaching for. It is the beta -> 0 limit of a
                     log-sum-exp over the hotspot's voxels.
         n_voxels    apparent volume alone; performs within noise of mass.
         depth       the single deepest voxel. Validation says this is clearly
                     worse: depth and volume disagree badly, and a site can
                     hold the map's deepest voxel yet be unremarkable in extent
                     (and vice versa).
         persistence worst of the four -- see _minima_persistence for why.

    Parameters
    ----------
    volmap : VolMap
        Probe map, favorable = negative, 0.0 = unoccupied.
    q : float
        Quantile of the map's own occupied voxels used as the contour.
        Ignored when ``level`` is given.
    alpha : float
        Persistence merge threshold as a fraction of (deepest voxel depth -
        contour depth).
    min_voxels : int
        Drop hotspots smaller than this.
    rank_by : {'mass', 'n_voxels', 'depth', 'persistence'}
    level : float, optional
        Absolute (negative) contour level, overriding ``q``.
    top_n : int, optional
        Keep only the top ``top_n`` rows after ranking.
    min_persistence : float, optional
        Additionally drop hotspots whose persistence is below this.
    smooth_sigma : float, optional
        Gaussian pre-smoothing (voxels). Leave None for Boltzmann maps: they
        are already smooth, and smoothing flattens ridges, balloons catchments
        and pulls peaks toward zero.
    connectivity : int
        Watershed voxel connectivity (1 = faces, 3 = full 26-neighbour).
    return_labels : bool
        Also return the (nx, ny, nz) integer label array (0 = background).

    Returns
    -------
    pd.DataFrame with columns
        rank, label_id, peak_value, mean_value, depth, mass, persistence,
        n_voxels, volume_A3, x, y, z, cx, cy, cz
    where (x, y, z) is the world-space position of the hotspot's deepest voxel
    -- the point to mark and the point validation scores -- and (cx, cy, cz) is
    the voxel centroid. ``df.attrs`` carries 'level' and 'tau'.

    Known failure modes (measured, not hypothetical)
    ------------------------------------------------
    * Broad, buried apolar crevices outrank shallow solvent-exposed glycan
      grooves. On 1PMH the Trp-lined native groove lands at rank 3-8, behind an
      Ala/Leu/Phe pocket 12 A away and a Leu/Met/Val/Ile crevice 18 A away, and
      it comes out split into two hotspots (Trp23/Trp113 and Trp60/Gln165)
      rather than one. Normalizing mass or depth per contacting atom was tried
      as a fix and made the ranking worse.
    * On 1o7v the map reproduces the known mis-prediction: the Arg92 pocket is
      rank 1 of 173 for the sialic-acid monosaccharide while the
      crystallographic Arg124 site is rank 5 (for sia26nag the order flips --
      Arg124 rank 2, Arg92 rank 3).
    * On the DC-SIGN tetramer, measured against the CRD-C binding Ca2+ itself:
      fuc13nag ranks it 2 of 94 and fucose 12 of 54, the oligomannosides 25-57,
      and monomannose, galactose and GlcNAc have no hotspot peak within 9 A of
      the ion. The mannosides' best signal is the Phe313/Asn311 patch ~9.7 A
      away.
    * About a third of a crystal ligand's monosaccharide residues sit on a
      top-10 hotspot (0.29 over the benchmark). Finding the site is much easier
      than placing every residue in it.
    * Ranking the same hotspots by nothing but the number of aromatic
      side-chain atoms lining them does as well as any map-derived statistic on
      this benchmark. Treat the aromatic count (annotate_hotspots) as context,
      never as a ranking term -- it carries no probe information.
    '''
    from skimage.segmentation import watershed

    field = _favorable_field(volmap, smooth_sigma)
    empty = pd.DataFrame(columns=_HOTSPOT_COLS)
    fav = field[field < 0]
    if fav.size == 0:
        return (empty, np.zeros(field.shape, int)) if return_labels else empty

    thr = float(np.quantile(fav, q)) if level is None else float(level)
    mask = field < thr
    if not mask.any():
        return (empty, np.zeros(field.shape, int)) if return_labels else empty

    seeds, pers, depth, into = _minima_persistence(field, mask, return_merge=True)
    if seeds.shape[0] == 0:
        return (empty, np.zeros(field.shape, int)) if return_labels else empty

    tau = float(alpha) * (-float(field.min()) + thr)   # alpha * (d_max - d_level)
    root = _merge_shallow_basins(pers, into, max(tau, 0.0))

    markers = np.zeros(field.shape, dtype=np.int64)
    markers[seeds[:, 0], seeds[:, 1], seeds[:, 2]] = np.arange(1, len(seeds) + 1)
    structure = ndimage.generate_binary_structure(3, connectivity)
    micro = watershed(field, markers=markers, mask=mask, connectivity=structure)
    lut = np.zeros(len(seeds) + 1, dtype=np.int64)
    lut[1:] = root + 1                                 # micro-basin -> hotspot
    labels = lut[micro]

    idx = np.unique(labels)
    idx = idx[idx > 0]
    if idx.size == 0:
        return (empty, labels) if return_labels else empty

    sizes = np.bincount(labels.ravel(), minlength=int(labels.max()) + 1)[idx]
    peaks = np.asarray(ndimage.minimum(field, labels, idx), dtype=float)
    means = np.asarray(ndimage.mean(field, labels, idx), dtype=float)
    mins = np.asarray(ndimage.minimum_position(field, labels, idx),
                      dtype=int).reshape(-1, 3)
    mass = np.asarray(ndimage.sum(np.clip(thr - field, 0, None), labels, idx),
                      dtype=float)
    coms = np.atleast_2d(ndimage.center_of_mass(np.ones(field.shape), labels, idx))

    origin = np.asarray(volmap.origin, dtype=float)
    v = _voxel_size(volmap)
    df = pd.DataFrame({
        'label_id': idx,
        'peak_value': peaks,
        'mean_value': means,
        'depth': -peaks,
        'mass': mass,
        'persistence': pers[idx - 1],
        'n_voxels': sizes.astype(int),
        'volume_A3': sizes.astype(float) * (v ** 3),
        'x': origin[0] + (mins[:, 0] + 0.5) * v,
        'y': origin[1] + (mins[:, 1] + 0.5) * v,
        'z': origin[2] + (mins[:, 2] + 0.5) * v,
        'cx': origin[0] + (coms[:, 0] + 0.5) * v,
        'cy': origin[1] + (coms[:, 1] + 0.5) * v,
        'cz': origin[2] + (coms[:, 2] + 0.5) * v,
    })

    df = df[df['n_voxels'] >= int(min_voxels)]
    if min_persistence is not None:
        df = df[df['persistence'] >= float(min_persistence)]
    if rank_by not in ('mass', 'n_voxels', 'depth', 'persistence'):
        raise ValueError(f"Unknown rank_by {rank_by!r}; choose 'mass', "
                         "'n_voxels', 'depth' or 'persistence'.")
    df = df.sort_values(rank_by, ascending=False, kind='mergesort')
    if top_n is not None:
        df = df.head(int(top_n))
    df = df.reset_index(drop=True)
    df.insert(0, 'rank', np.arange(1, len(df) + 1))
    df.attrs['level'] = thr
    df.attrs['tau'] = tau
    df.attrs['rank_by'] = rank_by
    return (df, labels) if return_labels else df



def attribute_hotspots_to_residues(volmap, receptor_pdb, q=0.10, alpha=0.2,
                                   rank_by='mass', level=None,
                                   min_voxels=3, min_persistence=None,
                                   top_n=None, radius=4.0, smooth_sigma=None,
                                   selection='not name *H*'):
    '''
    Attribute each ranked hotspot to the receptor residues that line it.

    This is the *geometric* attribution: for every hotspot, the receptor heavy
    atoms whose nearest hotspot voxel is within ``radius`` Angstroms are found,
    and their residues are reported ranked by proximity. It answers "which
    residues surround this hotspot", using only the map and the receptor PDB --
    no poses or PyRosetta. (Contact- and interaction-type attribution is a
    separate, ensemble-coupled step that folds into interface_energies.)

    Parameters
    ----------
    volmap : VolMap
        The probe map to segment (favorable = negative).
    receptor_pdb : str
        Receptor structure the map was built around.
    q, alpha, rank_by, level, min_voxels, min_persistence, top_n, smooth_sigma
        Passed through to find_hotspots for segmentation and ranking. Set
        top_n to attribute only the highest-ranked sites rather than every
        hotspot.
    radius : float
        A receptor atom lines a hotspot if within this distance (A) of any of
        the hotspot's voxels.
    selection : str
        MDAnalysis selection for the receptor atoms considered (default heavy).

    Returns
    -------
    pd.DataFrame, long-format, one row per (hotspot, lining residue):
        hotspot_rank, peak_value, chain, resid, resname, min_dist, n_atoms
    ranked by hotspot then ascending min_dist. Empty if no hotspots.
    '''
    import MDAnalysis as mda
    from scipy.spatial import cKDTree

    cols = ['hotspot_rank', 'peak_value', 'chain', 'resid', 'resname',
            'min_dist', 'n_atoms']
    df, labels = find_hotspots(volmap, q=q, alpha=alpha, rank_by=rank_by,
                               level=level, min_voxels=min_voxels,
                               min_persistence=min_persistence, top_n=top_n,
                               smooth_sigma=smooth_sigma, return_labels=True)
    if df.empty:
        return pd.DataFrame(columns=cols)

    # Receptor heavy-atom positions + per-atom residue identity.
    u = mda.Universe(receptor_pdb)
    atoms = u.select_atoms(selection)
    pos = atoms.positions
    resids = atoms.resids
    resnames = atoms.resnames
    try:
        chains = atoms.chainIDs
    except (AttributeError, mda.exceptions.NoDataError):
        chains = atoms.segids

    origin = np.asarray(volmap.origin, dtype=float)
    v = _voxel_size(volmap)

    rows = []
    for _, hs in df.iterrows():
        # World-space centers of this hotspot's member voxels.
        ijk = np.argwhere(labels == int(hs['label_id']))
        vox_centers = origin + (ijk + 0.5) * v
        # Nearest hotspot-voxel distance for every receptor atom.
        tree = cKDTree(vox_centers)
        dists, _ = tree.query(pos)
        within = dists <= radius
        if not np.any(within):
            continue
        lining = pd.DataFrame({
            'chain': chains[within], 'resid': resids[within],
            'resname': resnames[within], 'dist': dists[within],
        })
        agg = (lining.groupby(['chain', 'resid', 'resname'], observed=True)
                     .agg(min_dist=('dist', 'min'), n_atoms=('dist', 'size'))
                     .reset_index())
        agg.insert(0, 'peak_value', float(hs['peak_value']))
        agg.insert(0, 'hotspot_rank', int(hs['rank']))
        rows.append(agg.sort_values('min_dist'))

    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.concat(rows, ignore_index=True)[cols]
    out.attrs['level'] = df.attrs.get('level')
    out.attrs['radius'] = radius
    return out



def hotspot_points(volmap, labels, label_id):
    '''
    World-space centers of the voxels belonging to one hotspot.

    Mostly for geometry: lining-residue attribution, writing a sub-map, or
    measuring a hotspot's reach. It is NOT the anchor to hand
    rank_probes_at_site -- a hotspot can be 150 voxels across, and every probe
    then overlaps it trivially. Pass the hotspot *row* instead (its deepest
    voxel), or the feature you care about such as a metal ion. Measured on the
    DC-SIGN Ca2+ hotspot of the fucose map (10 probes), anchoring on all 23 of
    its voxels puts the biggest probe first and fucose 6th; on its peak voxel
    fucose rises to 3rd; on the ion itself the order is
    fuc13nag > fuc > oligomannoses > nag12man > man > gal > nag, which is the
    experimentally correct one.
    '''
    ijk = np.argwhere(np.asarray(labels) == int(label_id))
    origin = np.asarray(volmap.origin, dtype=float)
    return origin + (ijk + 0.5) * _voxel_size(volmap)


def annotate_hotspots(volmap, labels, hotspots, receptor_pdb, radius=4.5,
                      selection='not name *H*'):
    '''
    Add receptor-context columns to a find_hotspots table.

    For every hotspot, the receptor heavy atoms within ``radius`` of any of its
    voxels are counted and split by chemistry:

        n_contact    contacting receptor heavy atoms
        n_polar      of those, N or O
        polar_frac   n_polar / n_contact
        n_aromatic   side-chain ring atoms of TRP/TYR/PHE/HIS (CB and backbone
                     excluded)
        burial       mean number of receptor heavy atoms within 8 A of a
                     hotspot voxel

    These are context for reading a hotspot, deliberately NOT ranking terms.
    On the four-receptor benchmark, sorting the same hotspots by n_aromatic
    alone -- with the map values thrown away entirely -- recovers the
    crystallographic site at least as well as any map-derived statistic
    (median rank 2 vs 5). That is a statement about carbohydrate sites being
    aromatic-lined, not about the probe: an aromatic-weighted score would
    report the same ranking for every probe on a receptor and would score a
    site the probe never visits. Report these columns, rank on the map.
    '''
    import MDAnalysis as mda
    from scipy.spatial import cKDTree

    aromatic_res = {'TRP', 'TYR', 'PHE', 'HIS'}
    backbone = {'N', 'CA', 'C', 'O', 'CB'}

    u = mda.Universe(receptor_pdb)
    atoms = u.select_atoms(selection)
    names = np.array([str(n).strip() for n in atoms.names])
    resnames = np.array([str(r).strip() for r in atoms.resnames])
    is_polar = np.isin([n[:1] for n in names], ['N', 'O'])
    is_arom = np.array([(r in aromatic_res) and (n not in backbone)
                        for r, n in zip(resnames, names)])
    tree = cKDTree(atoms.positions)

    rows = []
    for lid in hotspots['label_id']:
        pts = hotspot_points(volmap, labels, lid)
        touched = set()
        for lst in tree.query_ball_point(pts, radius):
            touched.update(lst)
        idx = np.fromiter(touched, dtype=int)
        n_contact = int(idx.size)
        rows.append({
            'n_contact': n_contact,
            'n_polar': int(is_polar[idx].sum()) if n_contact else 0,
            'polar_frac': float(is_polar[idx].mean()) if n_contact else 0.0,
            'n_aromatic': int(is_arom[idx].sum()) if n_contact else 0,
            'burial': float(np.mean([len(x) for x in
                                     tree.query_ball_point(pts, 8.0)])),
        })
    out = hotspots.copy()
    for col in ('n_contact', 'n_polar', 'polar_frac', 'n_aromatic', 'burial'):
        out[col] = [r[col] for r in rows]
    return out


def rank_probes_at_site(ensembles, site, radius=4.0, beta=0.3,
                        score_name='interaction_energy', heavy_only=True):
    '''
    Rank probes at one site by Boltzmann site occupancy, which is free of the
    REF15 apolar-content offset.

    The question this answers
    -------------------------
    "Of everything this probe does on this receptor, what fraction of its
    bound population sits at this site?" -- i.e. where a probe goes, not how
    tightly it binds. For every probe, poses are weighted
    w_i = exp(-beta * E_i) / sum_j exp(-beta * E_j) over that probe's own
    ensemble, and the occupancy is the total weight of poses placing at least
    one heavy atom within ``radius`` of the site.

    Why occupancy and not energy
    ----------------------------
    REF15 interaction energy carries a per-probe offset set by apolar-carbon
    content (size-controlled on the DC-SIGN tetramer: fucose beats mannose and
    galactose by ~3.9 REU at the best pose and ~1.6 REU at the median,
    everywhere on the surface). Any *additive* per-probe offset cancels exactly
    in the softmax above, because it multiplies numerator and denominator by
    the same constant. So occupancy compares probes on a common scale that raw
    site energy does not. On the four-receptor benchmark occupancy ordered 41
    of 43 cognate/non-cognate probe pairs correctly; raw best site energy
    managed 38/43, but only because in three of the four systems the cognate
    probes also happen to be the largest and most apolar, so that number is
    confounded. At the DC-SIGN Ca2+, the one size-controlled site, occupancy
    gives fuc13nag > fuc > oligomannoses > nag12man > man > gal > nag -- the
    experimentally correct order, though the man/gal/nag tail rests on 26-34
    poses out of 5000 and should be read as "all three are weak", not as a
    ranking among them.

    What it cannot answer
    ---------------------
    * **Which probe binds the receptor more tightly.** Occupancy is normalized
      within each probe's own ensemble, so it is a conditional distribution
      over locations. A weak binder that has nowhere else to go can score a
      higher occupancy than a strong binder with several good sites.
    * **Anything, when the site is large relative to the probe.** A big probe
      trivially overlaps a big site. Anchor the site tightly -- a metal ion, a
      few native residues, or one hotspot's voxels via hotspot_points -- not a
      whole crystal oligosaccharide. On the DC-SIGN tetramer, anchoring on the
      full native tetramannose puts every probe at occupancy 0.36-0.59 and
      separates nothing; anchoring on the Ca2+ recovers the correct order.
    * **Mannose at the DC-SIGN Ca2+.** No statistic here rescues it: roughly
      1.3 REU of the fucose/mannose gap at that ion is genuinely site-specific
      in REF15, and the crystallographic O3+O4 bidentate chelate is never
      sampled by any probe.
    * The offset is only approximately additive -- it is larger in the deep
      tail (~3.9 REU at the best pose) than at the median (~1.6 REU) -- so the
      cancellation is good, not exact.

    Parameters
    ----------
    ensembles : mapping {label: GlycanDockEnsemble}
        Each needs in-memory ligand coordinates (from_poses / from_files) and
        a scoredata frame holding ``score_name``.
    site : array-like
        (3,) point, (N, 3) anchor points, or anything with x/y/z columns.
        A find_hotspots *row* (its deepest voxel) is the recommended anchor;
        so is a metal ion or a couple of native atoms. Do not pass a whole
        hotspot's voxels or a whole crystal oligosaccharide -- see above.
    radius : float
        A pose is "at the site" if any heavy atom is within this distance of
        any anchor point.
    beta : float
        Boltzmann weight temperature, 1/REU. 0.3 matches the b0p3 maps; the
        probe ordering is stable over 0.3-1.0.
    score_name : str
        scoredata column to weight on. Lower is better.
    heavy_only : bool
        Use heavy atoms only (default True).

    Returns
    -------
    pd.DataFrame, one row per probe, ranked by occupancy (descending):
        rank, probe, occupancy, n_site, n_total, site_fraction,
        log_enrichment, best_ie, median_ie, delta_ie, site_percentile
    ``delta_ie`` (best at site minus the probe's own ensemble median) is the
    offset-corrected depth, reported for context; ``site_percentile`` is the
    fraction of the probe's poses at least as good as its best pose here, and
    answers "is this site unusually good *for this probe*" -- a different
    question that ranks probes at chance (22/43 pairs) and must not be used as
    a probe ranking.
    '''
    from scipy.spatial import cKDTree

    anchors = site
    if hasattr(site, 'columns'):                     # DataFrame
        anchors = site[['x', 'y', 'z']].to_numpy(dtype=float)
    elif hasattr(site, 'index') and not isinstance(site, np.ndarray):
        try:                                         # Series / hotspot row
            anchors = np.asarray([site['x'], site['y'], site['z']], dtype=float)
        except (KeyError, TypeError):
            anchors = np.asarray(site, dtype=float)
    anchors = np.atleast_2d(np.asarray(anchors, dtype=float))
    tree = cKDTree(anchors)

    rows = []
    for label, ens in ensembles.items():
        coords = np.asarray(ens.ligand_coordinates(heavy_only=heavy_only),
                            dtype=float)
        energy = np.asarray(ens.scoredata[score_name], dtype=float)
        n_models, n_atoms = coords.shape[0], coords.shape[1]
        if len(energy) != n_models:                  # tolerate a short table
            n = min(len(energy), n_models)
            coords, energy, n_models = coords[:n], energy[:n], n
        dist, _ = tree.query(coords.reshape(-1, 3))
        at_site = (dist <= radius).reshape(n_models, n_atoms).any(axis=1)

        w = np.exp(-float(beta) * (energy - energy.min()))
        w /= w.sum()
        occupancy = float(w[at_site].sum())
        frac = float(at_site.mean())
        median_ie = float(np.median(energy))
        if at_site.any():
            best = float(energy[at_site].min())
            pct = float((energy <= best).mean())
        else:
            best, pct = np.nan, np.nan
        rows.append({
            'probe': label, 'occupancy': occupancy,
            'n_site': int(at_site.sum()), 'n_total': int(n_models),
            'site_fraction': frac,
            'log_enrichment': (float(np.log(occupancy / frac))
                               if occupancy > 0 and frac > 0 else np.nan),
            'best_ie': best, 'median_ie': median_ie,
            'delta_ie': best - median_ie if at_site.any() else np.nan,
            'site_percentile': pct,
        })

    out = (pd.DataFrame(rows)
             .sort_values('occupancy', ascending=False, kind='mergesort')
             .reset_index(drop=True))
    out.insert(0, 'rank', np.arange(1, len(out) + 1))
    out.attrs['radius'] = radius
    out.attrs['beta'] = beta
    return out

def plot_component_sweep(volmap, min_voxels=3, smooth_sigma=None, ax=None):
    '''
    Plot distinct-hotspot count vs contour level (a tuning aid for how many
    contours to draw and where they start to bleed). Marks the peak-resolution
    level chosen by 'components' mode.
    '''
    import matplotlib.pyplot as plt

    levels, counts = component_sweep(volmap, min_voxels=min_voxels,
                                     smooth_sigma=smooth_sigma)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(levels, counts, marker='.')
    if counts.size and counts.max() > 0:
        l_peak = levels[int(np.argmax(counts))]
        ax.axvline(l_peak, color='crimson', ls='--',
                   label=f'peak @ {l_peak:.2f}')
        ax.legend()
    ax.set_xlabel('contour level (REU, favorable = negative)')
    ax.set_ylabel(f'distinct hotspots (>= {min_voxels} voxels)')
    ax.set_title('Component sweep')
    return ax


def extract_interface_energies(ensemble, models=None, score_function=None,
                               init_flags='-include_sugars -mute all',
                               store=True, verbose=True):
    '''
    Compute per-term interaction energies between each glycan ligand
    residue and the protein residues it contacts, by re-scoring poses in
    PyRosetta and decomposing the two-body energies per residue pair.

    REQUIRES PyRosetta -- run this on the Ubuntu partition / HPC. The
    import is local so analysis.py still imports on systems without it.

    Why this and not the POSE_ENERGIES_TABLE: that table stores each
    residue's *total* energy with every two-body term summed and split
    50/50 between partners, so the residue->residue pairing is lost and
    cannot be recovered. ScoreFunction.residue_pair_energy recomputes the
    full two-body energy for one (glycan, protein) pair -- including
    hydrogen bonds -- which is exactly the Newhouse-style decomposition.

    Re-scoring is the expensive step, so pass a filtered/clustered subset
    of `models` (e.g. from filter_by_score or a dominant cluster from
    cluster_ensemble_poses).

    Parameters
    ----------
    ensemble : GlycanDockEnsemble
        Built with from_poses, so scoredata carries each pose's file (plain
        or inside an archive).
    models : list of int, optional
        scoredata index (model_num) values to process. Defaults to all.
    score_function : pyrosetta ScoreFunction, optional
        Defaults to ref2015 (the GlycanDock scoring function). Pass the
        exact score function used for docking for full consistency.
    init_flags : str
        Flags for pyrosetta.init() if PyRosetta is not already
        initialized. Must include sugar support to read glycan PDBs.
    store : bool
        Store the result on ensemble.interface_energies.

    Returns
    -------
    pd.DataFrame (long format) with columns:
        model_num, glycan_resnum, glycan_label,
        protein_resnum, protein_label, term, weighted
    '''
    import pyrosetta
    from pyrosetta import Pose, pose_from_pdb
    from pyrosetta.rosetta.core.import_pose import pose_from_pdbstring
    from pyrosetta.rosetta.core.scoring import (
        EMapVector, name_from_score_type)
    from glycographer.archive import read_pose_text, split_pose_path

    # Initialize PyRosetta only if needed (defensive about API name):
    try:
        initialized = pyrosetta.rosetta.basic.was_init_called()
    except Exception:
        initialized = False
    if not initialized:
        pyrosetta.init(init_flags)

    sfxn = score_function or pyrosetta.get_fa_scorefxn()
    weights = sfxn.weights()
    nonzero_terms = list(sfxn.get_nonzero_weighted_scoretypes())

    if ensemble.scoredata is None:
        raise ValueError('No scoredata; run read_poses/from_poses first.')
    if models is None:
        models = list(ensemble.scoredata.index)
    file_for = dict(zip(ensemble.scoredata.index,
                        ensemble.scoredata['pose_file']))

    # Reuse the IUPAC labels already parsed from the energies table:
    gly_label_map = {}
    if ensemble.residue_energies is not None:
        gsub = ensemble.residue_energies[ensemble.residue_energies.is_glycan]
        gly_label_map = dict(zip(gsub.residue_num.astype(int),
                                 gsub.residue_label.astype(str)))

    cols = {k: [] for k in ('model_num', 'glycan_resnum', 'glycan_label',
                             'protein_resnum', 'protein_label', 'term',
                             'weighted')}

    for m in models:
        if split_pose_path(file_for[m])[0] is None:
            pose = pose_from_pdb(file_for[m])
        else:
            pose = Pose()
            pose_from_pdbstring(pose, read_pose_text(file_for[m]))
        sfxn(pose)
        energy_graph = pose.energies().energy_graph()
        pdb_info = pose.pdb_info()
        n = pose.total_residue()

        glycan_res = [i for i in range(1, n + 1)
                      if pose.residue(i).is_carbohydrate()]

        for i in glycan_res:
            res_i = pose.residue(i)
            gly_label = gly_label_map.get(i, f'glycan_{i}')
            for j in range(1, n + 1):
                res_j = pose.residue(j)
                if res_j.is_carbohydrate() or not res_j.is_protein():
                    continue
                # Only pairs with a scoring edge can have nonzero
                # two-body energy -- this is the natural contact filter.
                if energy_graph.find_energy_edge(i, j) is None:
                    continue
                emap = EMapVector()
                sfxn.residue_pair_energy(res_i, res_j, pose, emap)

                if pdb_info is not None:
                    prot_label = f'{res_j.name3()}{pdb_info.number(j)}'
                else:
                    prot_label = f'{res_j.name3()}{j}'

                for st in nonzero_terms:
                    val = emap[st] * weights[st]
                    if val == 0.0:
                        continue
                    cols['model_num'].append(m)
                    cols['glycan_resnum'].append(i)
                    cols['glycan_label'].append(gly_label)
                    cols['protein_resnum'].append(j)
                    cols['protein_label'].append(prot_label)
                    cols['term'].append(name_from_score_type(st))
                    cols['weighted'].append(val)

        if verbose:
            print(f'Decomposed interface energies for model {m}')

    interface_energies = pd.DataFrame({
        'model_num': np.asarray(cols['model_num'], dtype=np.int32),
        'glycan_resnum': np.asarray(cols['glycan_resnum'], dtype=np.int32),
        'glycan_label': pd.Categorical(cols['glycan_label']),
        'protein_resnum': np.asarray(cols['protein_resnum'], dtype=np.int32),
        'protein_label': pd.Categorical(cols['protein_label']),
        'term': pd.Categorical(cols['term']),
        'weighted': np.asarray(cols['weighted'], dtype=np.float32),
    })

    if store:
        ensemble.interface_energies = interface_energies
    return interface_energies


def aggregate_interface(iface, scoredata=None, models=None, by_cluster=False):
    '''
    Mean per-term interaction energy for each (glycan, protein) residue pair.

    Averaging glycan-protein interaction energies is only physically
    meaningful within a single binding mode -- across a near-global probe
    scan the glycan occupies different pockets in different poses. Pass
    by_cluster=True (with scoredata carrying a cluster_id column from
    cluster_ensemble_poses) to get one matrix per cluster.

    Parameters
    ----------
    iface : pd.DataFrame
        Long-format interface energy table (GlycanDockEnsemble.interface_energies)
        with columns: model_num, glycan_label, protein_label, term, weighted.
    scoredata : pd.DataFrame, optional
        Per-pose score table indexed by model_num. Required (with a
        'cluster_id' column) when by_cluster is True.
    models : list of int, optional
        Restrict to these model_num values (e.g. top-scoring poses) before
        averaging. Defaults to all poses present in iface.
    by_cluster : bool
        Average within each pose cluster instead of pooling all poses.

    Returns
    -------
    pd.DataFrame
        Columns: [cluster_id,] glycan_label, protein_label, term, weighted
        where 'weighted' is the mean interaction energy (kcal/mol).
    '''
    df = iface if models is None else iface[iface.model_num.isin(models)]
    keys = ['glycan_label', 'protein_label', 'term']
    if by_cluster and scoredata is not None:
        df = df.merge(scoredata[['cluster_id']], left_on='model_num',
                      right_index=True)
        df = df[df['cluster_id'].notna()]
        keys = ['cluster_id'] + keys
    return df.groupby(keys, observed=True)['weighted'].mean().reset_index()


def plot_term_heatmaps(agg, terms=None, cluster=None, cmap='vlag',
                       figsize=None):
    '''
    Grid of glycan x protein heatmaps, one panel per REF15 energy term.

    Uses a diverging colormap centered at zero: favorable (negative)
    interactions are blue, unfavorable (positive) are red. The color scale
    is shared across panels so terms are directly comparable.

    Parameters
    ----------
    agg : pd.DataFrame
        Output of aggregate_interface.
    terms : list of str, optional
        Which energy terms to plot (one panel each). Defaults to all present.
    cluster : hashable, optional
        If agg has a cluster_id column, plot only this cluster.
    cmap : str
        Diverging matplotlib/seaborn colormap name.
    figsize : tuple, optional
        Overrides the auto-computed figure size.

    Returns
    -------
    matplotlib.figure.Figure
    '''
    import matplotlib.pyplot as plt
    import seaborn as sns

    if cluster is not None and 'cluster_id' in agg.columns:
        agg = agg[agg.cluster_id == cluster]
    if terms is None:
        terms = list(pd.unique(agg['term']))

    ncols = min(3, len(terms))
    nrows = int(np.ceil(len(terms) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=figsize or (4.5 * ncols, 3.5 * nrows),
                             squeeze=False)

    # Shared symmetric color scale across all term panels:
    vmax = float(np.nanmax(np.abs(agg['weighted']))) or 1.0

    for ax, term in zip(axes.flat, terms):
        mat = (agg[agg.term == term]
               .pivot_table(index='glycan_label', columns='protein_label',
                            values='weighted'))
        sns.heatmap(mat, ax=ax, cmap=cmap, center=0, vmin=-vmax, vmax=vmax,
                    cbar_kws={'label': 'kcal/mol'})
        ax.set_title(term)
        ax.set_xlabel('protein residue')
        ax.set_ylabel('glycan residue')

    # Hide any unused panels in the grid:
    for ax in axes.flat[len(terms):]:
        ax.axis('off')

    fig.tight_layout()
    return fig


def plot_interface_bars(agg):
    '''
    Newhouse-style summary: per protein residue, total interaction energy
    grouped by glycan residue and faceted by cluster (sums over all terms).

    Parameters
    ----------
    agg : pd.DataFrame
        Output of aggregate_interface. If it carries a cluster_id column the
        plot is faceted into one panel per cluster.

    Returns
    -------
    seaborn.axisgrid.FacetGrid
    '''
    import seaborn as sns

    group_cols = [c for c in agg.columns if c not in ('term', 'weighted')]
    summed = (agg.groupby(group_cols, observed=True)['weighted']
                 .sum().reset_index())

    col = 'cluster_id' if 'cluster_id' in summed.columns else None
    g = sns.catplot(data=summed, x='protein_label', y='weighted',
                    hue='glycan_label', col=col, kind='bar',
                    height=4, aspect=1.4, errorbar=None)
    g.set_axis_labels('protein residue', 'interaction energy (kcal/mol)')
    for ax in g.axes.flat:
        ax.tick_params(axis='x', rotation=90)
        ax.axhline(0, color='k', lw=0.5)
    g.tight_layout()
    return g