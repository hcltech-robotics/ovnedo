# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
import numpy as np
import torch


def mesh_topology(faces: torch.Tensor):
    device = faces.device
    if not len(faces):
        empty = torch.empty((0, 2), dtype=torch.long, device=device)
        return empty, empty.clone(), empty.clone()
    f = faces.detach().cpu().numpy().astype(np.int64, copy=False)
    nf = len(f)
    e0 = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    e1 = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    u = np.minimum(e0, e1)
    v = np.maximum(e0, e1)
    face_ids = np.tile(np.arange(nf, dtype=np.int64), 3)
    stride = int(v.max()) + 1
    keys = u * stride + v
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    u_s = u[order]
    v_s = v[order]
    f_s = face_ids[order]
    first = np.empty(len(keys_s), dtype=bool)
    first[0] = True
    first[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, len(keys_s)))
    if counts.max() > 2:
        raise ValueError("cloth edges must belong to at most two triangles")
    edges_np = np.stack((u_s[starts], v_s[starts]), axis=1)
    hinge_pos = starts[counts == 2]
    if len(hinge_pos):
        f0 = f_s[hinge_pos]
        f1 = f_s[hinge_pos + 1]
        face_pairs_np = np.stack((np.minimum(f0, f1), np.maximum(f0, f1)), axis=1)
        shared_edges_np = np.stack((u_s[hinge_pos], v_s[hinge_pos]), axis=1)
    else:
        face_pairs_np = np.empty((0, 2), dtype=np.int64)
        shared_edges_np = np.empty((0, 2), dtype=np.int64)
    return (
        torch.from_numpy(edges_np).to(device),
        torch.from_numpy(face_pairs_np).to(device),
        torch.from_numpy(shared_edges_np).to(device),
    )


def contact_filter_keys(faces, edges, vertex_count, cut_pairs=None, *, enabled=True):
    """Exclude incident faces and edges, including coincident corners across a seam."""
    if not enabled:
        return faces.new_empty(0), edges.new_empty(0)
    from scipy import sparse

    groups = np.arange(vertex_count)
    if cut_pairs is not None:
        a, b = cut_pairs.detach().cpu().numpy().T
        adjacency = sparse.csr_matrix(
            (np.ones(len(a), dtype=bool), (a, b)), shape=(vertex_count, vertex_count)
        )
        # Intersecting cuts can connect more than two copies of a corner.
        _, groups = sparse.csgraph.connected_components(adjacency, directed=False)

    def incidence(elements):
        ids = groups[elements.detach().cpu().numpy()]
        rows = np.repeat(np.arange(len(ids)), ids.shape[1])
        return sparse.csr_matrix(
            (np.ones(ids.size, dtype=bool), (rows, ids.ravel())), shape=(len(ids), vertex_count)
        )

    def keys(matrix):
        matrix.eliminate_zeros()
        matrix.sort_indices()
        entries = matrix.tocoo()
        values = entries.row.astype(np.int64) * matrix.shape[1] + entries.col
        return torch.from_numpy(values).to(faces.device)

    vt = incidence(faces).T.tocsr()
    if cut_pairs is not None:
        vt = vt[groups]
    ev = incidence(edges)
    ee = ev @ ev.T
    ee.setdiag(False)
    return keys(vt), keys(ee)


def _spread_bits_10(n: torch.Tensor) -> torch.Tensor:
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


def morton_mesh_permutation(rest: torch.Tensor, faces: torch.Tensor):
    lo = rest.amin(0)
    span = (rest.amax(0) - lo).clamp_min(1e-6)
    q = ((rest - lo) / span * 1023.0).clamp(0, 1023).to(torch.int64)
    code = _spread_bits_10(q[:, 0]) | (_spread_bits_10(q[:, 1]) << 1) | (_spread_bits_10(q[:, 2]) << 2)
    perm = torch.argsort(code)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(len(perm), device=rest.device)
    face_order = torch.argsort(inv_perm[faces].amin(1))
    return perm, inv_perm, face_order
