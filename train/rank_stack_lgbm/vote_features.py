"""Task 2 question features from OPPONENT-IDENTITY votes.

Per game, an identifier (train.hsl3_identifier, run on the opponent's moves by a fold model that never trained on that game) names the
K = 30 most likely training players with probabilities (vote file: games, cls_arg [G, K], cls_p [G, K], cls_players).  Their known ranks
give a distribution over the opponent's rank; a transition table P(opponent rank | target rank, handicap class, target colour) turns it
into a per-game likelihood of the target's rank; a question's games are combined into a feature vector (naive-Bayes log-likelihood,
averaged vote masses, confident top-1 votes, coverage).
"""
import os

import numpy as np


def temper(p, tau, ncls):
    """Re-temper truncated posteriors p [G, K] (top-K probabilities); the remaining mass is spread evenly over the other classes."""
    if tau == 1.0: return p
    R = max(ncls - p.shape[1], 1); rest = np.clip(1.0 - p.sum(1), 1e-7, 1.0); num = p.astype(np.float64) ** tau; Z = num.sum(1) + R * (rest / R) ** tau
    return (num / Z[:, None]).astype(np.float32)


def fit_temperature(f, player):
    """Temperature (grid 0.8..2.0, step 0.05) minimising the NLL of the true player on an own-side held-out vote file (truth known)."""
    z = np.load(f); yy = player[z["games"]]; cls = z["cls_players"]; hit = cls[z["cls_arg"]] == yy[:, None]; ok = np.isin(yy, cls); p = z["cls_p"].astype(np.float64); R = max(len(cls) - p.shape[1], 1)
    rest = np.clip(1.0 - p.sum(1), 1e-7, 1.0); best = (1e9, 1.0)
    for tau in np.arange(0.8, 2.01, 0.05):
        num = p ** tau; Z = num.sum(1) + R * (rest / R) ** tau; pt = np.where(hit.any(1), (num * hit).sum(1), (rest / R) ** tau) / Z; nll = float(-np.log(np.maximum(pt[ok], 1e-12)).mean())
        if nll < best[0]: best = (nll, float(round(tau, 2)))
    print(f"calibration {os.path.basename(f)}: top-1 acc {float(hit[ok, 0].mean()):.4f} top-5 {float(hit[ok, :5].any(1).mean()):.4f} in-top-K {float(hit[ok].any(1).mean()):.4f} | temperature {best[1]} (nll {best[0]:.4f})", flush=True)
    return best[1]


def load_votes(files, n_games, prank, own=None, taus=None):
    """Average the vote files per game (several files = identifiers / folds).  own: player of each training game (a target is never
    its own opponent: its votes are removed and the list re-sorted).  taus: one temperature per file.
    -> M [n_games, 10] rank mass of the identified opponent, kn (mass of labelled players), t1p (top-1 probability), t1r (top-1 rank),
       cov (game has a vote)."""
    M = np.zeros((n_games, 10), np.float32); kn = np.zeros(n_games, np.float32); t1p = np.zeros(n_games, np.float32); t1r = np.zeros(n_games, np.int64); cnt = np.zeros(n_games, np.float32)
    for i, f in enumerate(files):
        z = np.load(f); g = z["games"]; k = g < n_games; g = g[k]; arg = z["cls_arg"][k]; p = z["cls_p"][k].astype(np.float32); cr = prank[z["cls_players"]][arg]
        if taus is not None: p = temper(p, taus[i], len(z["cls_players"]))
        if own is not None:
            self_hit = z["cls_players"][arg] == own[g][:, None]; p = np.where(self_hit, 0.0, p).astype(np.float32)
            o_ = np.argsort(-p, 1, kind="stable"); p = np.take_along_axis(p, o_, 1); cr = np.take_along_axis(cr, o_, 1)
        Mf = np.zeros((len(g), 10), np.float32)
        for j in range(arg.shape[1]): np.add.at(Mf, (np.arange(len(g)), cr[:, j]), p[:, j])
        M[g] += Mf; kn[g] += p.sum(1); t1p[g] += p[:, 0]; t1r[g] = cr[:, 0]; cnt[g] += 1
    c = np.maximum(cnt, 1)[:, None]
    return M / c, kn / c[:, 0], t1p / c[:, 0], t1r, cnt > 0


def trans_table(M, kn, t1p, t1r, y, hcls, col):
    """P(opponent rank = j | target rank = r, handicap class, target colour) [2, 2, 10, 10] from the vote masses of confidently identified
    opponents (top-1 probability > 0.5), smoothed towards the band kernel P(j - r) of the same handicap class / colour (strength 20)."""
    Tt = np.zeros((2, 2, 10, 10))
    for h in (0, 1):
        for c in (0, 1):
            s = (hcls == h) & (col == c) & (t1p > 0.5); band = np.zeros(21)
            C = np.zeros((10, 10)); np.add.at(C, y[s], M[s] / np.maximum(kn[s], 1e-6)[:, None])
            for r in range(10):
                for j in range(10): band[j - r + 10] += C[r, j]
            band = (band + 1e-3) / (band.sum() + 21e-3)
            for r in range(10):
                prior = np.array([band[j - r + 10] for j in range(10)]); prior /= prior.sum(); Tt[h, c, r] = (C[r] + 20.0 * prior) / (C[r].sum() + 20.0)
    return Tt


def game_like(M, kn, hcls, col, Tt):
    """Per-game likelihood over the target's rank r: sum_j M[j] P(j | r) + 0.1 * unlabelled mass + 1e-4 -> [G, 10]."""
    L = np.zeros((len(M), 10), np.float32)
    for h in (0, 1):
        for c in (0, 1):
            s = (hcls == h) & (col == c)
            if s.any(): L[s] = M[s] @ Tt[h, c].T.astype(np.float32)
    return L + np.maximum(1 - kn, 0)[:, None] * 0.1 + 1e-4


def question_features(Q, M, kn, t1p, t1r, L, hcls, col, glen):
    """Q: [(game indices, n)] -> float32 [len(Q), 83]: size, colour, handicap share, game length mean / std; per handicap class the
    mean vote mass [10], the confident top-1 rank histogram [10] and its share; naive-Bayes log-likelihood [10], its posterior [10],
    mean log-likelihood [10], argmax, expected rank, mean labelled mass, mean top-1 probability, shares with top-1 > 0.5 / > 0.9."""
    out = []
    for ix, n in Q:
        h1 = hcls[ix] == 1; f = [n / 20.0, float(col[ix[0]]), h1.mean(), glen[ix].mean(), glen[ix].std()]
        ll = np.log(L[ix]).sum(0); ll = ll - ll.max(); pp = np.exp(ll); pp /= pp.sum(); llt = np.log(L[ix]).mean(0); llt = llt - llt.max()
        for s in (~h1, h1):
            k = max(int(s.sum()), 1); f += list(M[ix][s].sum(0) / k); conf = s & (t1p[ix] > 0.5); v = np.zeros(10); np.add.at(v, t1r[ix][conf], 1.0); f += list(v / max(int(conf.sum()), 1)); f.append(conf.sum() / k)
        f += list(ll) + list(pp) + list(llt) + [float(ll.argmax()), float((pp * np.arange(10)).sum()), kn[ix].mean(), t1p[ix].mean(), (t1p[ix] > 0.5).mean(), (t1p[ix] > 0.9).mean()]
        out.append(f)
    return np.asarray(out, np.float32)


def rank_head_game(files, n_games):
    """Opponent-side rank head of the identifiers: per game the mean softmax(rank_logp) over the vote files (NaN without a vote) [G, 10]."""
    S_ = np.zeros((n_games, 10)); c = np.zeros(n_games)
    for f in files:
        z = np.load(f); g = z["games"]; lp = z["rank_logp"].astype(np.float64); p_ = np.exp(lp - lp.max(1, keepdims=True)); p_ /= p_.sum(1, keepdims=True)
        k = g < n_games; np.add.at(S_, g[k], p_[k]); np.add.at(c, g[k], 1)
    out = np.full((n_games, 10), np.nan); ok = c > 0; out[ok] = S_[ok] / c[ok][:, None]; return out


def rank_head_question(Q, G):
    """Per question: mean probability [10], mean log probability [10], E[rank] mean / std, coverage -> float32 [len(Q), 23]."""
    ER = (G * np.arange(10)).sum(1); F = []
    for ix, n in Q:
        e = ER[ix]; okk = ~np.isnan(e)
        if okk.sum() == 0: F.append(np.full(23, np.nan)); continue
        p_ = G[ix][okk]; F.append(np.r_[p_.mean(0), np.log(p_ + 1e-4).mean(0), e[okk].mean(), e[okk].std(), okk.mean()])
    return np.array(F, np.float32)
