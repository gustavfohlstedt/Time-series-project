"""Betygsätter en inlämning som servern gör.

Två lägen:
  python server_score.py [fil]              provdatan: samma perioder och anrop som tsa26_benchmark
  python server_score.py [fil] --slump 50   50 omgångar med 3 slumpvisa 14-dagarsperioder 1994–2012
                                            (projectData26_extended2.mat) -> förväntad testpoäng
Utan fil betygsätts ../Inlamning/run_all.py.

Mått per prediktion:
  MSE-kvot  : medel över perioderna av MSE / MSE_naiv   -> poäng (< 1: 1 poäng, <= 0.5: 2 poäng), som tsa26_benchmark
  RMSE-kvot : medel över perioderna av RMSE / RMSE_naiv -> det som visas per del på serverns topplista
Delarnas RMSE-kvot är medel över delens prediktioner (A: 2 st, B och C: 6 st).
"""

import os
import runpy
import sys
from datetime import date, timedelta

import numpy as np
from scipy.io import loadmat

from tsa26_benchmark import PERIODS, PERIOD_DAYS, K, PREDICTS

HERE = os.path.dirname(os.path.abspath(__file__))
TRIAL_DATA = os.path.join(HERE, '..', 'projectData26.mat')
LATER_DATA = os.path.join(HERE, '..', 'projectData26_extended2.mat')   # 1988-01-01 – 2012-09-30
SUBMISSION = os.path.join(HERE, '..', 'Inlamning', 'run_all.py')
DAY0 = date(1988, 1, 1)                                                # dag 1 i datafilerna

# Topplistan (dold data) 2026-12-08, som jämförelse. Obs: andra perioder än våra.
LEADERBOARD = {'test2 (stab?)': (0.973, 0.792, 0.786),
               'grupp 2': (1.175, 0.881, 0.865),
               'grupp 3': (1.228, 0.912, 0.903),
               'grupp 4 (naiv)': (1.000, 1.000, 1.000),
               'grupp 5': (1.010, 0.978, 0.937)}

LABELS = [(name, i, sig, k) for name, signals in PREDICTS.items() for i, sig in enumerate(signals) for k in K]


def load(path):
    mat = loadmat(path)
    return {'waterflow': mat['waterflowData'].ravel(), 'temp': mat['tempData'].ravel(), 'nbd': mat['nbdData'].ravel()}


def score(path, data, starts):
    """Kör inlämningen på perioderna som börjar på dag `starts` (dag 1 = 1988-01-01), som servern.
    Returnerar {(name, sig, k): (MSE-kvot, RMSE-kvot, RMSE-kvoter per period)}."""
    solutions = runpy.run_path(path)                  # ny laddning varje gång, så att state i solutionC nollställs
    calls = sorted((t - k, t, k) for start in starts for k in K for t in range(start, start + PERIOD_DAYS))
    predictions = {}
    for last, t, k in calls:
        p = {'waterflow': data['waterflow'][:last].copy(), 'temp': data['temp'][:last].copy(),
             'nbd': data['nbd'][:last].copy(), 'k': k, 't': t}
        for name, signals in PREDICTS.items():
            values = np.ravel(solutions[name](p))
            assert len(values) == len(signals) and np.all(np.isfinite(values)), f'{name} returnerade {values}'
            predictions[name, k, t] = values

    result = {}
    for name, i, sig, k in LABELS:
        y = data[sig]
        mse_r = []
        for start in starts:
            days = range(start, start + PERIOD_DAYS)
            mse = np.mean([(y[t - 1] - predictions[name, k, t][i]) ** 2 for t in days])
            naive_mse = np.mean([(y[t - 1] - y[t - k - 1]) ** 2 for t in days])
            mse_r.append(mse / naive_mse)
        mse_r = np.array(mse_r)
        result[name, sig, k] = (mse_r.mean(), np.sqrt(mse_r).mean(), np.sqrt(mse_r))
    return result


def points(mse_ratio):
    return 2 if mse_ratio <= 0.5 else 1 if mse_ratio < 1 - 1e-9 else 0


def part_summary(result):
    """{del: (RMSE-kvot, poäng)}"""
    out = {}
    for name, signals in PREDICTS.items():
        keys = [(name, sig, k) for sig in signals for k in K]
        out[name[-1]] = (np.mean([result[key][1] for key in keys]), sum(points(result[key][0]) for key in keys))
    return out


def compare_leaderboard(parts):
    print('\nJämförelse med topplistan (dold data, andra perioder, så bara en fingervisning):')
    print(f'{"":16} {"Del A":>7} {"Del B":>7} {"Del C":>7}')
    print(f'{"VI":16} {parts["A"]:7.3f} {parts["B"]:7.3f} {parts["C"]:7.3f}')
    for group, (a, b, c) in LEADERBOARD.items():
        print(f'{group:16} {a:7.3f} {b:7.3f} {c:7.3f}')
    for j, part in enumerate('ABC'):
        place = 1 + sum(v[j] < parts[part] for v in LEADERBOARD.values())
        print(f'Del {part}: plats {place} av {len(LEADERBOARD) + 1}')


def run_trial(path):
    starts = [(date.fromisoformat(d) - DAY0).days + 1 for d in PERIODS]
    result = score(path, load(TRIAL_DATA), starts)
    print(f'{"prediktion":26} {"MSE-kvot":>9} {"poäng":>6} {"RMSE-kvot":>10}   RMSE-kvot per period')
    for name, i, sig, k in LABELS:
        mse_ratio, rmse_ratio, per = result[name, sig, k]
        label = f'{name}_{sig}_k{k}'
        print(f'{label:26} {mse_ratio:9.4f} {points(mse_ratio):6d} {rmse_ratio:10.4f}   {np.round(per, 4)}')
    parts = part_summary(result)
    for part, (rmse_ratio, pts) in parts.items():
        print(f'Del {part}: RMSE-kvot {rmse_ratio:.3f}, {pts}/{4 * len(PREDICTS["solution" + part])} poäng')
    print(f'Totalt {sum(p for _, p in parts.values())}/28 poäng')
    compare_leaderboard({part: v[0] for part, v in parts.items()})


def run_random(path, n_runs=50, seed=0, first='1994-01-01'):
    """n_runs omgångar, var och en med 3 slumpvisa 14-dagarsperioder (som inte överlappar) efter `first`."""
    data = load(LATER_DATA)
    lo = (date.fromisoformat(first) - DAY0).days + 1
    hi = len(data['waterflow']) - PERIOD_DAYS + 1                      # sista möjliga startdag
    rng = np.random.default_rng(seed)
    runs = []
    def naive_ok(start):
        # hoppa över perioder där naiva felet är exakt 0 (t.ex. ingen nederbörd alls) -> kvoten blir 0/0
        days = np.arange(start, start + PERIOD_DAYS)
        return all(np.any(data[sig][days - 1] != data[sig][days - k - 1]) for sig in data for k in K)

    for r in range(n_runs):
        while True:
            starts = np.sort(rng.integers(lo, hi + 1, size=3))
            if np.all(np.diff(starts) >= PERIOD_DAYS) and all(naive_ok(s) for s in starts):
                break
        runs.append(score(path, data, [int(s) for s in starts]))
        if (r + 1) % 10 == 0:
            print(f'  {r + 1}/{n_runs} omgångar klara', flush=True)

    print(f'\n{n_runs} omgångar, 3 slumpvisa perioder 1994–2012 (seed {seed})')
    print(f'{"prediktion":26} {"median MSE-kvot":>16} {"andel 0p":>9} {"1p":>6} {"2p":>6} {"E[poäng]":>9} {"medel RMSE-kvot":>16}')
    for name, i, sig, k in LABELS:
        mse = np.array([run[name, sig, k][0] for run in runs])
        rmse = np.array([run[name, sig, k][1] for run in runs])
        pts = np.array([points(m) for m in mse])
        label = f'{name}_{sig}_k{k}'
        print(f'{label:26} {np.median(mse):16.3f} {np.mean(pts == 0):9.2f} {np.mean(pts == 1):6.2f} '
              f'{np.mean(pts == 2):6.2f} {pts.mean():9.2f} {rmse.mean():16.3f}')

    print()
    parts_runs = [part_summary(run) for run in runs]
    for part in 'ABC':
        rmse = np.array([pr[part][0] for pr in parts_runs])
        pts = np.array([pr[part][1] for pr in parts_runs])
        max_pts = 4 * len(PREDICTS['solution' + part])
        print(f'Del {part}: E[poäng] {pts.mean():.2f}/{max_pts} (min {pts.min()}, max {pts.max()})   '
              f'RMSE-kvot medel {rmse.mean():.3f}, 10–90 % [{np.percentile(rmse, 10):.3f}, {np.percentile(rmse, 90):.3f}]')
    total = np.array([sum(pr[part][1] for part in 'ABC') for pr in parts_runs])
    print(f'Totalt: E[poäng] {total.mean():.2f}/28 (min {total.min()}, max {total.max()})')
    compare_leaderboard({part: np.mean([pr[part][0] for pr in parts_runs]) for part in 'ABC'})


if __name__ == '__main__':
    args = sys.argv[1:]
    n_runs = None
    if '--slump' in args:
        j = args.index('--slump')
        n_runs = int(args[j + 1])
        del args[j:j + 2]
    path = os.path.abspath(args[0]) if args else SUBMISSION
    if n_runs:
        run_random(path, n_runs)
    else:
        run_trial(path)
