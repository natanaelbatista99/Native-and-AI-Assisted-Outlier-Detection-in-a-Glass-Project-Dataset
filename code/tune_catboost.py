"""
Busca aleatória do CatBoost (Tabela 7), separada do notebook principal.

POR QUE ESTE SCRIPT EXISTE
--------------------------
No notebook, a busca roda 2 x n_núcleos processos ao mesmo tempo (16 numa máquina
de 8 núcleos). Com depth de até 13 (árvores simétricas com 2^13 = 8192 folhas),
cada processo do CatBoost consome vários GB, e a RAM acaba ("CatBoostError: bad
allocation"). Aqui o padrão é 1 processo por vez usando todos os núcleos
(o CatBoost paraleliza bem internamente), o que mantém o uso de memória baixo.

O QUE ELE GARANTE (mesmo protocolo do notebook, seção 9.2)
-----------------------------------------------------------
* mesma base (RefractiveIndex_clean.csv, colunas zeradas removidas -> 63 features);
* mesmo conjunto de desenvolvimento (hold-out de 10 %, seed 42, EXCLUÍDO);
* mesma grade, mesmas 200 combinações sorteadas (seed = TUNING_SEED + 3);
* mesma CV interna (KFold 5, shuffle, seed 42) e mesmo critério (RRMSE médio);
* grava no MESMO arquivo de cache: results/cache/tuning_CatBoost.csv.
  -> é retomável: combinações já avaliadas (inclusive as 48 do notebook) são puladas.
  -> pode interromper com Ctrl+C e rodar de novo depois; perde-se só a combinação em curso.

COMO USAR (a partir da pasta code/, no mesmo ambiente Python do notebook)
--------------------------------------------------------------------------
    python tune_catboost.py                 # 1 processo x todos os núcleos (recomendado)
    python tune_catboost.py --workers 2     # 2 processos x (núcleos/2) threads; mais rápido, usa ~2x RAM
    python tune_catboost.py --retry-failed  # tenta de novo combinações que falharam

Depois que terminar (200/200), rode o notebook de novo: a seção 9.2 lê este cache,
e as Tabelas 7, 8 e 3 são geradas normalmente.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from catboost import CatBoostRegressor, CatBoostError

# ---------------------------------------------------------------------------
# Configuração: TEM de ser idêntica à do notebook (seções 1, 2.2, 9.1 e 9.2)
# ---------------------------------------------------------------------------
SEED          = 42
TARGET        = 'RefractiveIndex'
HOLDOUT_FRAC  = 0.10
HOLDOUT_SEED  = SEED
N_ITER_SEARCH = 200
TUNING_FOLDS  = 5
TUNING_SEED   = SEED
MODEL_POS     = 3           # posição do CatBoost em BOOST_MODELS -> seed = TUNING_SEED + 3

HERE      = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / 'data' / 'RefractiveIndex_clean.csv'
CACHE_DIR = HERE.parent / 'results' / 'cache'
CACHE     = CACHE_DIR / 'tuning_CatBoost.csv'           # mesmo arquivo do notebook
FAIL_LOG  = CACHE_DIR / 'tuning_CatBoost_failed.csv'    # combinações que deram erro

# Grade da busca aleatória original (igual a GRID['CatBoost'] no notebook)
_n = 100
GRID = {'iterations':          np.linspace(100, 1000, _n, dtype=int).tolist(),
        'learning_rate':       np.round(np.linspace(0.01, 0.40, _n), 4).tolist(),
        'depth':               list(range(1, 15, 2)),
        'random_strength':     np.round(np.linspace(0.0, 1.0, _n), 4).tolist(),
        'bagging_temperature': np.round(np.linspace(0.0, 1.5, _n), 4).tolist(),
        'border_count':        list(range(128, 255, 14))}


def sample_trials(space, n_iter, seed):
    """Igual ao notebook: sorteia n_iter combinações com np.random.default_rng(seed)."""
    rng = np.random.default_rng(seed)
    return [{k: v[int(rng.integers(len(v)))] for k, v in space.items()} for _ in range(n_iter)]


def make_catboost(params, threads):
    """Igual a make_boost('CatBoost', ...) no notebook (bootstrap Bayesian fixo)."""
    return CatBoostRegressor(bootstrap_type='Bayesian', random_seed=SEED, thread_count=threads,
                             verbose=0, allow_writing_files=False, **params)


def eval_trial(params, Xn, yn, splits, threads):
    """RRMSE médio (e desvio, ddof=1) da CV interna de 5 folds."""
    sc = []
    for tr, te in splits:
        m = make_catboost(params, threads)
        m.fit(Xn[tr], yn[tr])
        p = m.predict(Xn[te])
        sc.append(np.sqrt(np.mean((yn[te] - p) ** 2)) / np.std(yn[te]))
        del m
    return float(np.mean(sc)), float(np.std(sc, ddof=1))


def run_one(t, params, Xn, yn, splits, threads):
    """Executa uma combinação e captura falhas de memória sem derrubar a busca."""
    t0 = time.time()
    try:
        r, s = eval_trial(params, Xn, yn, splits, threads)
        return t, r, s, None, time.time() - t0
    except (CatBoostError, MemoryError) as e:
        return t, np.nan, np.nan, f'{type(e).__name__}: {e}', time.time() - t0


def load_data():
    """Reproduz as seções 2.1 e 2.2 do notebook e devolve o conjunto de desenvolvimento."""
    df_raw = pd.read_csv(DATA_PATH)
    df = df_raw.loc[:, (df_raw != 0).any(axis=0)].copy()
    features = [c for c in df.columns if c != TARGET]
    assert len(df) == 47954 and len(features) == 63, 'A base não corresponde à do artigo.'
    idx_dev, idx_hold = train_test_split(df.index.values, test_size=HOLDOUT_FRAC,
                                         random_state=HOLDOUT_SEED, shuffle=True)
    idx_dev, idx_hold = np.sort(idx_dev), np.sort(idx_hold)
    # Conferência com o hold-out gravado pelo notebook (se existir)
    hold_csv = HERE.parent / 'results' / 'holdout_indices.csv'
    if hold_csv.exists():
        saved = pd.read_csv(hold_csv)['row_index'].values
        assert np.array_equal(np.sort(saved), idx_hold), 'Hold-out diferente do gravado pelo notebook!'
    X_dev, y_dev = df.loc[idx_dev, features], df.loc[idx_dev, TARGET]
    return X_dev.values, y_dev.values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=1,
                    help='processos simultâneos (padrão 1). Cada um usa núcleos/workers threads.')
    ap.add_argument('--retry-failed', action='store_true',
                    help='reavalia combinações registradas em tuning_CatBoost_failed.csv')
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    n_cpu   = os.cpu_count() or 1
    workers = max(1, args.workers)
    threads = max(1, n_cpu // workers)

    Xn, yn = load_data()
    splits = list(KFold(TUNING_FOLDS, shuffle=True, random_state=SEED).split(Xn))
    trials = sample_trials(GRID, N_ITER_SEARCH, TUNING_SEED + MODEL_POS)

    # ---- Retomada: o que já foi feito? -----------------------------------
    done = pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame(columns=['trial', 'rrmse', 'rrmse_std', 'params'])
    # Segurança: as combinações do cache têm de ser exatamente as que este script sorteia
    for _, row in done.iterrows():
        if json.loads(row['params']) != trials[int(row['trial'])]:
            sys.exit(f'ERRO: a combinação {row.trial} do cache não confere com o sorteio deste script. '
                     'A grade/seed divergiu do notebook; nada foi alterado.')
    failed = pd.read_csv(FAIL_LOG) if FAIL_LOG.exists() else pd.DataFrame(columns=['trial', 'error', 'params'])
    skip = set(done['trial'].astype(int))
    if not args.retry_failed:
        skip |= set(failed['trial'].astype(int))
    pending = [t for t in range(N_ITER_SEARCH) if t not in skip]

    print(f'CatBoost | {len(done)} combinações no cache, {len(failed)} com falha registrada, '
          f'{len(pending)} pendentes | {workers} processo(s) x {threads} threads')
    if not pending:
        print('Nada a fazer.')
    best = done['rrmse'].min() if len(done) else np.inf

    def record(t, r, s, err, dt):
        nonlocal best
        if err is None:
            pd.DataFrame({'trial': [t], 'rrmse': [r], 'rrmse_std': [s],
                          'params': [json.dumps(trials[t])]}).to_csv(
                CACHE, mode='a', header=not CACHE.exists(), index=False)
            best = min(best, r)
            msg = f'RRMSE = {r:.5f} (melhor: {best:.5f})'
        else:
            pd.DataFrame({'trial': [t], 'error': [err], 'params': [json.dumps(trials[t])]}).to_csv(
                FAIL_LOG, mode='a', header=not FAIL_LOG.exists(), index=False)
            msg = f'FALHOU ({err})'
        n_ok = len(pd.read_csv(CACHE)) if CACHE.exists() else 0
        print(f'  [{n_ok}/{N_ITER_SEARCH}] trial {t:3d} depth={trials[t]["depth"]:2d} '
              f'iter={trials[t]["iterations"]:4d} | {dt / 60:5.1f} min | {msg}', flush=True)

    try:
        if workers == 1:
            for t in pending:
                record(*run_one(t, trials[t], Xn, yn, splits, threads))
        else:
            from joblib import Parallel, delayed
            # return_as='generator_unordered' grava cada combinação assim que termina
            gen = Parallel(n_jobs=workers, return_as='generator_unordered')(
                delayed(run_one)(t, trials[t], Xn, yn, splits, threads) for t in pending)
            for res in gen:
                record(*res)
    except KeyboardInterrupt:
        print('\nInterrompido. O que já terminou está salvo; rode de novo para continuar.')
        return

    # ---- Resumo -------------------------------------------------------------
    done = pd.read_csv(CACHE).sort_values('rrmse').reset_index(drop=True)
    print(f'\nConcluídas: {len(done)}/{N_ITER_SEARCH}')
    if len(done):
        print(f'Melhor até agora: RRMSE = {done.loc[0, "rrmse"]:.5f} | {done.loc[0, "params"]}')
    if FAIL_LOG.exists():
        f = pd.read_csv(FAIL_LOG)
        f = f[~f.trial.isin(done.trial)]
        if len(f):
            print(f'{len(f)} combinação(ões) falharam e NÃO estão no cache: {sorted(f.trial.tolist())}. '
                  'Tente --retry-failed (de preferência com --workers 1) ou relate no artigo.')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
