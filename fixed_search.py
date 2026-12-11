
import numpy as np
from typing import Tuple, Set
from collections import deque
from graphs_and_forms import ClusterGraph, StructuralForm
from likelihoods_diffusion import diffusion_neg_loglike
import scoring
import structural_prior
from config import EPSILON, N_RESTARTS, PARTNERS_PER
from heapq import nlargest
import random
import pandas as pd

SUPPORTED_FORMS = ("partition", "tree")
REG_THETA = True  

def find_score(graph: ClusterGraph, form: StructuralForm, data: np.ndarray,
               alpha: float, reg_theta: bool = REG_THETA):
    """log P(D | S, alpha) + log P(S | F), with alpha held fixed."""
    entity_graph = scoring.cluster_graph_to_entity_graph(graph)
    ll = -diffusion_neg_loglike(data, entity_graph, is_similarity=False, alpha=alpha)
    prior = structural_prior.log_structural_prior(graph, form, reg_theta=reg_theta)
    return ll + prior, {"alpha": alpha, "log_likelihood": ll, "prior": prior}
 
 
def _store(graph, params):
    graph.metadata.setdefault("opt_params", {}).update(params)

def nodes_within_k(adj, start, k=None):
    """
    Return nodes within <= k hops of `start` (including neighbours, excluding start).

    If k is None, return all nodes reachable from `start` (unbounded BFS).
    """
    seen = {start}
    out = set()
    q = deque([start])
    dist = {start: 0}
    while q:
        u = q.popleft()
        if k is not None and dist[u] == k:
            continue
        for v in adj.get(u, ()):
            if v in seen:
                continue
            seen.add(v)
            out.add(v)
            q.append(v)
            if k is not None:
                dist[v] = dist[u] + 1
    return out



def greedy_search(form: StructuralForm,
                  data: np.ndarray,
                  n_entities: int,
                  is_similarity: bool,
                  restarts: int,
                  alpha: float) -> list[tuple[object, float]]:
    """
    Greedy top-down search for best cluster_graph under a given form.
    One best graph per restart is produced (local optimum). Returns list of (ClusterGraph, score).
    Higher score is better (maximising log posterior: likelihood + prior).
    """
    best_graphs = []

    for _ in range(restarts):
        current = form.initial_structure(n_entities)
        current_score, opt_params = find_score(current, form, data, alpha)
        current.metadata.setdefault("opt_params", {}).update(opt_params)
        best_this_restart = (current, current_score)
        improved = True
        while improved:
            improved = False
            candidate_graphs = []
            proposals = form.propose_splits(current)
            for P in proposals:
                if len(P.parent_members) <= 1:
                    continue # can't split
                new_graph, new_score = split_cluster(P, current, current_score, form, data, alpha)
                candidate_graphs.append((new_graph, new_score))
            if not candidate_graphs:
                break
            # pick best candidate among all possible single-cluster splits
            candidate_graphs.sort(key=lambda x: x[1], reverse=True)  # higher score first
            top_graph, top_score = candidate_graphs[0]

            refined_graph, refined_score, near_misses = refine_graph_topology(
                top_graph, top_score, form, data, is_similarity, alpha, near_k=4, radius=3,
            )
            if refined_score > top_score:
                top_graph, top_score = refined_graph, refined_score
            # the new graph scores worse than the last round --
            # do one last refinement with more costly searching
            # (swaps / moves between all nodes, moving individual entities)
            # and optimise lengths
            # else, exit loop
            if top_score < current_score + EPSILON:
                refined_graph, refined_score, near_misses = refine_graph_topology(
                    top_graph, top_score, form, data, is_similarity, alpha, near_k=4, radius=None)
                if refined_score > top_score:
                    top_graph, top_score = refined_graph, refined_score
                refined_graph, refined_score, near_misses = move_individual_entities(
                    top_graph, top_score, form, data, is_similarity, alpha, near_k=4, radius=None,
                )
                if refined_score > top_score:
                    top_graph, top_score = refined_graph, refined_score
                top_score, opt_params = find_score(top_graph, form, data, alpha)
                top_graph.metadata.setdefault("opt_params", {}).update(opt_params)                
            if top_score > current_score + EPSILON:
                current = top_graph
                current_score = top_score
                improved = True
                # update best for this restart
                if current_score > best_this_restart[1]:
                    best_this_restart = (current, current_score)
        best_graphs.append(best_this_restart)
    return best_graphs

def split_cluster(proposal, current, current_score, form: StructuralForm,
                  data: np.ndarray, alpha: float, near_k: int = 4) -> Tuple[ClusterGraph, float]:
    """
    Evaluate a proposed split by seeding two entities into `proposal.children` and greedily
    assigning the rest of the parent's members. Returns the best-scoring candidate graph.
    """
    # children are local lids (or product cell lids for product-level CG)
    child1, child2 = proposal.children[0], proposal.children[1]
    parent_members = list(proposal.parent_members)
    seeds: set[Tuple[int, int]] = set()
    if len(parent_members) <= 5:  # exhaustive unordered pairs
        for i in range(len(parent_members)):
            for j in range(i + 1, len(parent_members)):
                seeds.add((parent_members[i], parent_members[j]))
    else:
        # sample partners per member
        for m in parent_members:
            others = [o for o in parent_members if o != m]
            chosen = list(np.random.choice(others, size=PARTNERS_PER, replace=False))
            for o in chosen:
                seeds.add((m, o))

    seeds = list(seeds)
    # two stage optimisation
    # when searching through graphs to decide where to place each entity into the child nodes,
    # just return the log posterior with previously set weights as faster.
    # then, optimise the weights of the top scoring graph to return.
    candidate_graphs = []
    for (a, b) in seeds:
        for (seed_a, seed_b) in [(a, b),(b, a)]:
            # initialise candidate with topology and seed assignment
            candidate = proposal.split_graph.copy()
            # seed a and b
            assign = candidate.entity_assignments.copy()
            assign[seed_a] = child1
            assign[seed_b] = child2
            candidate.update_entity_assignments(assign)
            best_score, opt_params = find_score(candidate, form, data, alpha)
            candidate.metadata.setdefault("opt_params", {}).update(opt_params)
            others = [m for m in proposal.parent_members if m not in (seed_a, seed_b)]
            random.shuffle(others)
            for o in others:
                # try put o in child1
                cand1 = candidate.copy()
                a1 = cand1.entity_assignments.copy()
                a1[o] = child1
                cand1.update_entity_assignments(a1)
                score1, opt_params = find_score(cand1, form, data, alpha)
                cand1.metadata.setdefault("opt_params", {}).update(opt_params)
                # try put o in child2
                cand2 = candidate.copy()
                a2 = cand2.entity_assignments.copy()
                a2[o] = child2
                cand2.update_entity_assignments(a2)
                score2, opt_params = find_score(cand2, form, data, alpha)
                cand2.metadata.setdefault("opt_params", {}).update(opt_params)
                # choose better
                if score1 >= score2:
                    candidate = cand1
                    best_score = score1
                else:
                    candidate = cand2
                    best_score = score2
            candidate_graphs.append((candidate, best_score))
    candidate_graphs.sort(key=lambda x: (round(x[1], 8), np.random.random()), reverse=True)  # higher score first

    def split_survives(g) -> bool:
        """Return True if, after simplification, the original parent's members
        occupy >1 node along the split axis."""
        vals = [g.entity_assignments[i] for i in proposal.parent_members]
        return len(set(vals)) > 1

    # iterate best-to-worst candidate; accept first whose split survives simplification
    # if simplification collapses the split (all parent members end up in the same node),
    # treat that candidate as invalid and keep going down the list.
    # keep only candidates whose split survives simplification
    valid = []
    for cand, _ in candidate_graphs:
        simple = simplify_graph(cand)
        if split_survives(simple):
            valid.append(cand)
    if not valid:
        return current, current_score
    # optimise the top 1 + near_k graphs and return the best one
    finalists = valid[: max(1, min(1 + near_k, len(valid)))]
    best_graph = finalists[0]
    best_score, best_params = find_score(best_graph, form, data, alpha)
    for i, g in enumerate(finalists[1:]):
        s, params = find_score(g, form, data, alpha)
        if s > best_score:
            best_graph, best_score, best_params = g, s, params
    best_graph.metadata.setdefault("opt_params", {}).update(best_params)
    return best_graph, best_score

def simplify_graph(G) -> ClusterGraph:
    """
    Simplify a (cluster) graph in-place by repeatedly applying three rules:

      (a) remove any unoccupied cluster node with total cluster-degree ≤ 1
      (b) remove an unoccupied degree-2 node by wiring its two neighbours together
          (if tree, do not remove the root; also avoid removing parents in a hierarchy)
      (c) if tree: if a parent has ≥2 children that each have exactly 1 entity, merge two of them
          else (non-product graphs): if a node has one neighbour + 1 entity, move it to the neighbour and delete

    After each successful change the graph is normalised/updated.
    If one rule returns no change in a round, mark that rule "finished" and only try the other two next.
    Continue until all three rules make no change.
    """

    def rule_a(G) -> bool:
        counts = G.entity_counts()
        for lid in G.latent_adjacency.keys():
            if counts.get(lid, 0) == 0 and len(G.latent_adjacency.get(lid, ())) <= 1:
                G.remove_latents([lid])
                G.normalise()
                return True
        return False
    
    def rule_b(G) -> bool:
        counts = G.entity_counts()
        for lid in list(G.latent_adjacency.keys()):
            if counts.get(lid, 0) != 0:
                continue
            neighs = list(G.latent_adjacency.get(lid, ()))
            if len(neighs) != 2:
                continue
            if G.__class__.__name__ == "TreeClusterGraph":
                if lid in G.leaf_ids: continue
                par = G.parent.get(lid, None)
                kids = list(G.children.get(lid, set()))
                if par is None or len(kids) != 1: continue # only remove the simple chain case: exactly one parent and one child
                c = kids[0]
                G.set_parent_of(c, par)
                G.add_edges([(par, c)])
            else:
                u, v = neighs
                if u != v:
                    G.add_edges([(u, v)])
            G.remove_latents([lid])
            G.normalise()
            return True
        return False
    
    def rule_c(G) -> bool:
        """
        Tree branch:
            If a parent has >=2 children that each have exactly 1 entity, merge two of those children.
        Else (non-product graphs only):
            If a node has exactly one neighbour and exactly one entity, move its entity to the neighbour and delete the node.
        """
        if G.__class__.__name__ == "TreeClusterGraph":
            counts = G.entity_counts()
            for p in list(G.internal_ids):
                # children are leaf neighbours
                kids = [c for c in G.latent_adjacency.get(p, set()) if c in G.leaf_ids]
                ones = [c for c in kids if counts.get(c, 0) == 1]
                if len(ones) >= 2:
                    c1, c2 = ones[0], ones[1]
                    # move entity c2 -> c1
                    idx = int(np.where(G.entity_assignments == c2)[0][0])
                    G.entity_assignments[idx] = c1
                    neighs = set(G.latent_adjacency.get(c2, set())) - {c1}
                    G.add_edges([(c1, n) for n in neighs])
                    G.remove_latents([c2])
                    G.leaf_ids.discard(c2)
                    G.normalise()
                    return True
            return False

        # If a node has exactly one neighbour and exactly one entity:
        counts = G.entity_counts()
        for lid in G.latent_adjacency.keys():
            if counts.get(lid, 0) == 1 and len(G.latent_adjacency.get(lid, ())) == 1:
                neigh = list(G.latent_adjacency[lid])[0]
                # move the single entity
                idx = int(np.where(G.entity_assignments == lid)[0][0])
                G.entity_assignments[idx] = neigh
                # delete the node
                G.remove_latents([lid])
                G.normalise()
                return True
        return False

    RULES = (rule_a, rule_b, rule_c)
    not_changing: Set[int] = set()
    while True:
        # try each rule once per round unless didn't change last round
        for i, rule in enumerate(RULES):
            if i in not_changing:
                continue
            changed = rule(G)
            if not changed:
                # this rule finished for now; try others next round
                not_changing.add(i)
        # no rules changed this round; if all 3 are not changing, we are done
        if len(not_changing) == len(RULES):
            break
        # else: keep trying the remaining enabled rules in next round
    return G

def fast_score(graph, form, data, is_similarity, alpha):
    score, opt_params = find_score(graph, form, data, is_similarity, alpha)
    graph.metadata.setdefault("opt_params", {}).update(opt_params)
    return score

def refine_graph_topology(current, current_score, form, data, is_similarity, alpha, near_k=4, radius=None):
    """
    Try different ways to change to graph topology to see if it improves the score:
      (a) moving/swapping entities between nodes
      (b) tree/hierarchy reattachments
      (c) product-only: (i) attempt dimension collapse; (ii) moves/swaps on the product graph
    """
    best_graph = simplify_graph(current)
    best_score = current_score
    all_near_misses = []  # list of top k (graph, score) behind best_graph, best_score

    def consider(g, s):
        nonlocal best_graph, best_score, all_near_misses
        if s > best_score + EPSILON:
            best_graph, best_score = g, s
        else:
            all_near_misses.append((g, s))
            all_near_misses = nlargest(near_k, all_near_misses, key=lambda x: x[1])
    # movement/swaps of entities from one cluster to another
    # if product graph, only do this within a component
    graph, score, near_misses = move_and_swap_entities(best_graph, best_score, form, data, is_similarity, alpha, radius=radius)
    consider(graph, score)
    all_near_misses.extend(near_misses)
    # tree / hierarchy reattachments
    if form.name in ("tree", "hierarchy"):
        graph, score, near_misses = reattach_tree_hierarchy(best_graph, best_score, form, data, is_similarity, alpha)
        consider(graph, score)
        all_near_misses.extend(near_misses)
    # optimise lengths of the best graph
    best_score, opt_params = find_score(best_graph, form, data, alpha)
    best_graph.metadata.setdefault("opt_params", {}).update(opt_params)

    # finalise near misses (top-4 excluding the final best)
    all_near_misses = [ns for ns in all_near_misses if ns[1] <= best_score + EPSILON]
    all_near_misses = nlargest(near_k, all_near_misses, key=lambda x: x[1])
    return best_graph, best_score, all_near_misses

def move_individual_entities(G, base_score, form, data, is_similarity, alpha, near_k=4, radius=3):
    """
    """
    near_misses = []
    best_graph = G
    best_score = base_score
    improved = True
    while improved:
        improved = False
        current = best_graph
        adj = current.latent_adjacency
        nodes = list(current.latent_ids)
        within_k = {u: nodes_within_k(adj, u, radius) for u in nodes}
        assigns = current.entity_assignments
        counts = current.entity_counts()
        occupied_nodes = [u for u in nodes if counts.get(u, 0) > 0]
        random.shuffle(occupied_nodes)
        accepted_this_round = False
        for u in occupied_nodes:
            if form.name != "partition" and counts.get(u, 0) == 1:
                continue
            nbrs = sorted(within_k.get(u, set()))
            random.shuffle(nbrs)
            src_indices = np.where(assigns == u)[0].tolist()
            for i in src_indices:
                for v in nbrs:
                    if v == u:
                        continue
                    if form.name == 'tree' and v not in list(current.leaf_ids): continue
                    cand = current.copy()
                    na = cand.entity_assignments.copy()
                    na[i] = v
                    cand.update_entity_assignments(na)
                    cand = simplify_graph(cand)
                    s = fast_score(cand, form, data, is_similarity, alpha)
                    if s > best_score + EPSILON:
                        best_graph, best_score = cand, s
                        improved = True
                        accepted_this_round = True
                        break  # accept first improvement; restart outer loop
                    else:
                        near_misses.append((cand, s))
                if accepted_this_round:
                    break
            if accepted_this_round:
                break
    near_misses = nlargest(near_k, near_misses, key=lambda x: x[1])
    return best_graph, best_score, near_misses

def reattach_tree_hierarchy(G, base_score, form, data, is_similarity, alpha):
    """
    For trees (nodes+entities): reparent entities under any leaf; and move subtree roots.
    For hierarchies (nodes only): try reattaching nodes (no entity moves).
    """
    near_misses = []
    best_graph = G
    best_score = base_score
    improved = True
    while improved:
        improved = False
        G = best_graph
        def subtree_nodes(G, root: int) -> Set[int]:
            """Collect root plus all descendants using children map."""
            out = {root}
            stack = [root]
            while stack:
                x = stack.pop()
                for c in G.children_of(x):
                    if c not in out:
                        out.add(c)
                        stack.append(c)
            return out
        # (nodes) move a subtree rooted at u by reconnecting u to a different t
        nodes = list(G.latent_ids)
        for u in nodes:
            old_par = G.parent.get(u, None)
            if old_par is None:
                # root: do not move
                continue
            u_sub = subtree_nodes(G, u)  # u plus all descendants
            # valid new parents: any node != u, not old_par, and not in u's subtree
            candidates = [t for t in nodes if t != u and t != old_par and t not in u_sub]
            random.shuffle(candidates)
            for t in candidates:
                if form.name == 'tree' and t not in list(G.internal_ids): continue
                cand = G.copy()
                # detach u from old parent in adjacency
                if old_par in cand.latent_adjacency:
                    cand.latent_adjacency[old_par].discard(u)
                cand.latent_adjacency.setdefault(u, set()).discard(old_par)
                # update hierarchy bookkeeping
                cand.set_parent_of(u, t)
                # attach u under new parent in adjacency
                cand.latent_adjacency.setdefault(t, set()).add(u)
                cand.latent_adjacency.setdefault(u, set()).add(t)
                cand.normalise()
                cand = simplify_graph(cand)
                s = fast_score(cand, form, data, is_similarity, alpha)
                if s > best_score + EPSILON:
                    improved = True
                    best_graph, best_score = cand, 
                else:
                    near_misses.append((cand, s))
    near_misses = nlargest(4, near_misses, key=lambda x: x[1])
    return best_graph, best_score, near_misses

def move_and_swap_entities(G: ClusterGraph, base_score, form, data, is_similarity, alpha,
                         radius=None):
    """Moves and swaps for non-product ClusterGraphs."""
    near_misses = []
    best_graph = G
    best_score = base_score
    improved = True
    while improved:
        improved = False
        current_graph = best_graph
        adj = current_graph.latent_adjacency
        nodes = list(current_graph.latent_ids)
        within_k = {u: nodes_within_k(adj, u, radius) for u in nodes}
        assigns = current_graph.entity_assignments
        counts = {u: int(np.sum(assigns == u)) for u in nodes}
        occupied = [u for u in nodes if counts[u] > 0]
        random.shuffle(occupied)
        # moves
        for u in occupied:
            # don't allow large structural change by moving all entities away from an internal node in a hierarchy
            # (also true for trees but here internal nodes are unoccupied by definition)
            if form.name == 'hierarchy' and u not in list(current_graph.leaf_ids()): continue 
            neighs = sorted(within_k[u])
            random.shuffle(neighs)
            for v in neighs:
                if v == u:
                    continue
                if form.name == 'tree' and v not in list(current_graph.leaf_ids): continue
                cand = current_graph.copy()
                na = cand.entity_assignments.copy()
                na[assigns == u] = v
                cand.update_entity_assignments(na)
                cand = simplify_graph(cand)
                s = fast_score(cand, form, data, is_similarity, alpha)
                if s > best_score + EPSILON:
                    improved = True
                    best_graph, best_score = cand, s
                else:
                    near_misses.append((cand, s))
        # swaps (between two occupied nodes)
        occ_copy = occupied[:]
        random.shuffle(occ_copy)
        for i, u in enumerate(occ_copy):
            for v in occ_copy[i+1:]:
                if v not in within_k[u]:
                    continue
                cand = current_graph.copy()
                na = cand.entity_assignments.copy()
                mask_u = assigns == u
                mask_v = assigns == v
                na[mask_u] = v
                na[mask_v] = u
                cand.update_entity_assignments(na)
                cand = simplify_graph(cand)
                s = fast_score(cand, form, data, is_similarity, alpha)
                if s > best_score + EPSILON:
                    improved = True
                    best_graph, best_score = cand, s
                else:
                    near_misses.append((cand, s))
    near_misses = nlargest(4, near_misses, key=lambda x: x[1])
    return best_graph, best_score, near_misses

def fit_over_alpha(alphas, forms, data, n_entities, seed=0):
    """Best structure for every (form, alpha).
    Returns {(form_name, alpha): (graph, score)}; graph is the ClusterGraph itself."""
    results = {f.name: {} for f in forms}
    for form in forms:
        print(f'Testing form: {form.name}')
        i = 1
        for a in alphas:
            a = float(a)
            random.seed(seed)
            np.random.seed(seed)
            graphs = greedy_search(form, data, n_entities, False, N_RESTARTS, a)
            graphs.sort(key=lambda x: x[1], reverse=True)
            top_graph, top_score = graphs[0]
            results[form.name][a] = (top_graph, top_score)
            if i%10 == 0:
                print(f'{i} alphas tested')
            i += 1
    return results

def summarize(results):
    """Returns (best_graphs, scores, clusters):
    best_graphs - {alpha: graph}, the highest-scoring structure across forms at each alpha
    scores      - best score per alpha (rows) and form (columns)
    clusters    - number of clusters of each form's best structure, same layout"""
    results_by_struct = {}
    for form, data in results.items():
        rows = [{'alpha': key, 'clusters': val[0].n_latents(), 'score': val[1], 'graph': val[0]} for (key, val) in data.items()]
        form_df = pd.DataFrame(rows)
        results_by_struct[form] = form_df
    return results_by_struct