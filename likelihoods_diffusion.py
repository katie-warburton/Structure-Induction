
import numpy as np
from scipy.optimize import minimize
from graphs_and_forms import EntityGraph
from typing import Tuple, Dict, Any, List, Optional
from config import *
import warnings
import logging
import math


LOG_ALPHA_MIN, LOG_ALPHA_MAX = None, None# might be worth changing these
NOISE = 1e-6 # removes lack of positive semidefintness due to precision errors 

def node_sort_key(x):
    """
    Total order for different node id types:
      - ints -> bucket 0, key (0, int(x))
      - tuples (e.g., (rgid, cgid)) -> bucket 1, key (1, len, *tuple)
    """
    if isinstance(x, int):
        return (0, int(x))
    if isinstance(x, tuple):
        return (1, len(x), *x)
    

def edge_sort_key(e):
    u, v = e
    ku, kv = node_sort_key(u), node_sort_key(v)
    return (ku, kv) if ku <= kv else (kv, ku)


def build_matrix_layout(entity_graph) -> Tuple[List[int], Dict[int,int]]:
    """
    Return (node_order_gids, gid_to_idx) where
      node_order_gids = entity_gids + cluster_cids
      gid_to_idx maps a global node id to its row/col index in matrices.
    """
    node_order_gids = list(entity_graph.entity_gids) + list(entity_graph.cluster_cids)
    gid_to_idx = {gid: i for i, gid in enumerate(node_order_gids)}
    return node_order_gids, gid_to_idx


def compute_weight_matrix(edge_lengths: np.ndarray,
                          ordered_edges: List[Tuple[int,int]],
                          gid_to_idx: Dict[int,int],
                          n_nodes: int) -> np.ndarray:
    """
    Compute weight matrix W where for each edge (i,j): w_ij = 1 / e_ij.
    """
    if len(edge_lengths) != len(ordered_edges):
        raise ValueError(f"edge_lengths length {len(edge_lengths)} "
                         f"does not match ordered_edges length {len(ordered_edges)}")
    
    W = np.zeros((n_nodes, n_nodes), dtype=float)
    for k, (u_gid, v_gid) in enumerate(ordered_edges):
        length = float(edge_lengths[k])
        w = 1.0 / length
        u = gid_to_idx[u_gid]
        v = gid_to_idx[v_gid]
        W[u, v] = w
        W[v, u] = w

    return W


def compute_graph_laplacian(W: np.ndarray, normalized: bool = False) -> np.ndarray:
    """Compute Laplacian Δ = E − W where E is diagonal with row sums of W."""
    row_sums = np.sum(W, axis=1)
    E = np.diag(row_sums)
    L = E - W
    if normalized:
        # handle nodes with zero degree
        inv_sqrt_degrees = np.zeros_like(row_sums, dtype=float)
        nonzero = row_sums > 0
        # calculate L_norm = Delta^0.5 @ L @ Delta^0.5
        inv_sqrt_degrees[nonzero] = 1.0 / np.sqrt(row_sums[nonzero])
        E_inv_sqrt = np.diag(inv_sqrt_degrees)
        L = E_inv_sqrt @ L @ E_inv_sqrt
    return L

def diffusion_kernel(L: np.ndarray, alpha: float) -> np.ndarray:
    eigval, eigvec = np.linalg.eigh(L)
    exp_eigenvalues = np.exp(-alpha * eigval)
    K = eigvec @ np.diag(exp_eigenvalues) @ eigvec.T
    K = (K + K.T) / 2 # ensure symmetry despite numerical precision errors
    return K

# TO DO: add functionality for analyitical calculation of gradient
def diffusion_neg_loglike(D_or_S: np.ndarray,
                       entity_graph: EntityGraph,
                       is_similarity: bool,
                       alpha: float,
                       normalizedL: bool = False) -> float:
    '''
    Calculate the gaussian negative log-likelihood of a graph using a diffusion kernel with 
    alpha controlling the diffusion rate.
    The function returns the negative loglikelihood of a normalized or un-normalized graph Laplacian. 
    '''
    n_ent = entity_graph.n_entities
    if is_similarity:
        S = np.asarray(D_or_S, dtype=float)
        if S.shape != (n_ent, n_ent):
            raise ValueError(f"Similarity matrix must be {n_ent}x{n_ent}, got {S.shape}.")
        f_eff = EFF_M
    else:
        D = np.asarray(D_or_S, dtype=float)
        if D.shape[0] != n_ent:
            raise ValueError(f"Feature matrix has {D.shape[0]} rows but entity_graph has {n_ent} entities.")
        _, f = D.shape
        f_eff = float(f)
        # empirical covariance matrix
        S = (D @ D.T) / f_eff 
    # Build Laplacian from weight matrix of graph edges
    node_order_gids, gid_to_idx = build_matrix_layout(entity_graph)
    n_nodes = len(node_order_gids)
    ordered_edges = sorted(entity_graph.edges, key=edge_sort_key) # list of (gid,gid)
    # ??? maybe
    # external_edges = {frozenset(edge) for edge in entity_graph.edges_external}
    # edge_lengths = np.array([
    #         1.0 if frozenset(edge) in external_edges else 2.0 for edge in ordered_edges ])
    edge_lengths = np.ones(len(ordered_edges))
    W = compute_weight_matrix(edge_lengths, ordered_edges, gid_to_idx, n_nodes)
    L = compute_graph_laplacian(W, normalized=normalizedL)
    # Build diffusion kernel
    K_full = diffusion_kernel(L, alpha)
    K = K_full[:n_ent, :n_ent]
    K = K + NOISE * np.eye(n_ent)
    # Cholesky decomposition to find neg loglike of gaussian dist
    C = np.linalg.cholesky(K)
    logdet_K = 2.0 * np.sum(np.log(np.diag(C)))
    K_inv_S = np.linalg.solve(C.T, np.linalg.solve(C, S))
    neg_loglik = 0.5 * f_eff * (n_ent * np.log(2 * np.pi) + logdet_K + np.trace(K_inv_S))
    return neg_loglik

# TO DO: change to analytical gradient (if decide to use)
def compute_hessian(func, x, epsilon=1e-4, *args, **kwargs):
    """
    Finite-difference Hessian using central differences on the objective.
    """
    x = np.asarray(x, dtype=float)
    n = x.size# should only  be 1 as we're just fitting alpha
    H = np.zeros((n, n), dtype=float)
    f0 = func(x, *args, **kwargs)
    for i in range(n):
        dx = np.zeros_like(x)
        dx[i] = epsilon
        f_plus = func(x + dx, *args, **kwargs)
        f_minus = func(x - dx, *args, **kwargs)
        H[i, i] = (f_plus - 2 * f0 + f_minus) / epsilon**2
    return H

def laplace_correction(func, x_star: np.ndarray,
                       epsilon: float = 1e-4):
    """
    Compute the Laplace approximation correction: 0.5 * (d * log(2π) - log|H|)
      where H is the Hessian of the negative log-posterior evaluated at its mode.
    """
    H = compute_hessian(func, x_star, epsilon)
    d = H.shape[0]
    try:
        L = np.linalg.cholesky(H)
        log_det_H = 2 * np.sum(np.log(np.diag(L)))
        correction = 0.5 * (d * np.log(2 * np.pi) - log_det_H)
        return correction
    except np.linalg.LinAlgError:
        warnings.warn(
            "Hessian is not positive definite at the found mode. "
            "The Laplace approximation is invalid."
            "Returning -inf."
        )
        return -np.inf

def diffusion_neg_log_posterior(log_alpha: float, D_or_S: np.ndarray,
                                entity_graph: EntityGraph, is_similarity: bool,
                                normalizedL: bool =False) -> float: 
    """
    Calculate the negative log-posterior of the log of alpha.
    """
    alpha = np.exp(log_alpha)
    # Negative log-likelihood
    neg_loglik = diffusion_neg_loglike(D_or_S, entity_graph, is_similarity,
                                            alpha, normalizedL)
    # Negative log-prior: log_alpha ~ Normal(MU_ALPHA, SIGMA_ALPHA^2)
    neg_logprior = (0.5 * ((log_alpha - MU_ALPHA) / SIGMA_ALPHA)**2  + np.log(SIGMA_ALPHA) + 0.5 * np.log(2 * np.pi))
    # print(f'likelihood: {neg_loglik}, prior: {neg_logprior}')
    return neg_loglik + neg_logprior


## TO CONSIDER: Should I use a prior on alpha or not
def diffusion_log_marginal_likelihood(data: np.ndarray, entity_graph,
                            is_similarity: bool) -> Tuple[float, Dict[str, Any]]:
    # def obj(x):
    #     log_alpha = x[0]
    #     return diffusion_neg_log_posterior(log_alpha, data, entity_graph, is_similarity=is_similarity)    

    def obj(x):
        alpha = np.exp(x[0])
        return diffusion_neg_loglike(data, entity_graph, is_similarity, alpha)
   
    result = minimize(obj, x0=np.log([1.0]), method="L-BFGS-B", bounds = [(LOG_ALPHA_MIN, LOG_ALPHA_MAX)])
    if not result.success:
        warnings.warn(f"Alpha optimisation did not converge: {result.message}")
    x_star = result.x
    neglogpost_at_mode = obj(x_star)
    # log_posterior = -neglogpost_at_mode
    # laplace_corr = laplace_correction(obj, x_star)
    # log_marginal = log_posterior + laplace_corr
    params = {'Alpha': np.exp(x_star[0]), 'Log_alpha': x_star[0]}
    return -neglogpost_at_mode, params
    # return log_marginal, params