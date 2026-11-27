from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TABLES_DIR = BASE_DIR / "results" / "tables"


def run_ga_for_dataset(
    payload: dict,
    population_size: int = 12,
    generations: int = 8,
    mutation_rate: float = 0.12,
    alpha_penalty: float = 0.005,
    random_state: int = 42,
) -> tuple[list[str], dict]:
    """Simple Genetic Algorithm for binary feature mask selection on X_train_scaled."""
    rng = np.random.default_rng(random_state)
    X_train = payload["X_train_scaled"]
    y_train = payload["y_train"].to_numpy()
    X_test = payload["X_test_scaled"]
    y_test = payload["y_test"].to_numpy()
    feature_names = list(payload["feature_names"])
    n_features = len(feature_names)

    # Use a fast, deterministic stratified subset for GA fitness evaluation (keeps runtime practical)
    max_ga_samples = 15000
    if len(y_train) > max_ga_samples:
        idx_1 = np.where(y_train == 1)[0]
        idx_0 = np.where(y_train == 0)[0]
        n1 = int(max_ga_samples * (len(idx_1) / len(y_train)))
        n0 = max_ga_samples - n1
        sub_idx = np.concatenate([
            rng.choice(idx_1, size=min(n1, len(idx_1)), replace=False),
            rng.choice(idx_0, size=min(n0, len(idx_0)), replace=False),
        ])
        rng.shuffle(sub_idx)
        X_ga = X_train.iloc[sub_idx].to_numpy()
        y_ga = y_train[sub_idx]
    else:
        X_ga = X_train.to_numpy()
        y_ga = y_train

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    fitness_cache: dict[tuple[int, ...], float] = {}

    def evaluate_mask(mask: np.ndarray) -> float:
        if mask.sum() == 0:
            return 0.0
        key = tuple(int(b) for b in mask)
        if key in fitness_cache:
            return fitness_cache[key]

        cols = np.where(mask == 1)[0]
        clf = LogisticRegression(max_iter=500, random_state=random_state)
        scores = cross_val_score(clf, X_ga[:, cols], y_ga, cv=cv, scoring="f1", n_jobs=1)
        mean_f1 = float(np.mean(scores))
        sparsity_ratio = float(mask.sum()) / float(n_features)
        fitness = mean_f1 - (alpha_penalty * sparsity_ratio)
        fitness_cache[key] = fitness
        return fitness

    # Baseline (all features) test performance
    t0 = time.perf_counter()
    base_clf = LogisticRegression(max_iter=500, random_state=random_state)
    base_clf.fit(X_train.to_numpy(), y_train)
    base_pred = base_clf.predict(X_test.to_numpy())
    base_acc = float(accuracy_score(y_test, base_pred))
    base_f1 = float(f1_score(y_test, base_pred, zero_division=0))

    # Initialize population (ensure at least ~40% features active on average)
    population = (rng.random((population_size, n_features)) < 0.5).astype(int)
    for row in population:
        if row.sum() == 0:
            row[rng.integers(0, n_features)] = 1

    best_mask = population[0].copy()
    best_fitness = -1.0

    for gen in range(generations):
        fitnesses = np.array([evaluate_mask(ind) for ind in population])
        gen_best_idx = int(np.argmax(fitnesses))
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = float(fitnesses[gen_best_idx])
            best_mask = population[gen_best_idx].copy()

        # Elitism: keep top 2 individuals
        elite_indices = np.argsort(fitnesses)[-2:]
        next_pop = [population[i].copy() for i in elite_indices]

        while len(next_pop) < population_size:
            # Tournament selection (size 3)
            cands = rng.choice(population_size, size=3, replace=False)
            p1 = population[cands[int(np.argmax(fitnesses[cands]))]].copy()

            cands2 = rng.choice(population_size, size=3, replace=False)
            p2 = population[cands2[int(np.argmax(fitnesses[cands2]))]].copy()

            # Single-point crossover
            cp = int(rng.integers(1, n_features))
            child = np.concatenate([p1[:cp], p2[cp:]])

            # Bit-flip mutation
            mut_draw = rng.random(n_features) < mutation_rate
            child = np.where(mut_draw, 1 - child, child)
            if child.sum() == 0:
                child[int(rng.integers(0, n_features))] = 1

            next_pop.append(child)

        population = np.array(next_pop[:population_size], dtype=int)
        print(f"  [{payload['dataset_name']}] Generation {gen + 1}/{generations} | Best Fitness: {best_fitness:.4f} | Selected: {int(best_mask.sum())}/{n_features}")

    # Final check on population after last generation
    final_fitnesses = np.array([evaluate_mask(ind) for ind in population])
    last_best_idx = int(np.argmax(final_fitnesses))
    if final_fitnesses[last_best_idx] > best_fitness:
        best_fitness = float(final_fitnesses[last_best_idx])
        best_mask = population[last_best_idx].copy()

    selected_idx = np.where(best_mask == 1)[0]
    selected_features = [feature_names[i] for i in selected_idx]

    # Selected features test performance
    ga_clf = LogisticRegression(max_iter=500, random_state=random_state)
    ga_clf.fit(X_train.iloc[:, selected_idx].to_numpy(), y_train)
    ga_pred = ga_clf.predict(X_test.iloc[:, selected_idx].to_numpy())
    ga_acc = float(accuracy_score(y_test, ga_pred))
    ga_f1 = float(f1_score(y_test, ga_pred, zero_division=0))

    elapsed_sec = round(time.perf_counter() - t0, 2)

    summary = {
        "dataset": payload["dataset_name"],
        "total_features": n_features,
        "selected_features_count": len(selected_features),
        "ga_execution_time_sec": elapsed_sec,
        "all_features_test_acc": round(base_acc, 4),
        "ga_selected_test_acc": round(ga_acc, 4),
        "all_features_test_f1": round(base_f1, 4),
        "ga_selected_test_f1": round(ga_f1, 4),
        "selected_features_list": ", ".join(selected_features),
    }
    return selected_features, summary


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    pbd_payload = joblib.load(MODELS_DIR / "preprocessed_phishbd.joblib")
    phiu_payload = joblib.load(MODELS_DIR / "preprocessed_phiusiil.joblib")

    print("\nRunning Genetic Algorithm Feature Selection on PhishBD_2026...")
    pbd_selected, pbd_summary = run_ga_for_dataset(pbd_payload)

    print("\nRunning Genetic Algorithm Feature Selection on PhiUSIIL...")
    phiu_selected, phiu_summary = run_ga_for_dataset(phiu_payload)

    ga_bundle = {
        "phishbd_selected_features": pbd_selected,
        "phiusiil_selected_features": phiu_selected,
        "phishbd_summary": pbd_summary,
        "phiusiil_summary": phiu_summary,
    }
    joblib.dump(ga_bundle, MODELS_DIR / "ga_selected_features.joblib")

    summary_df = pd.DataFrame([pbd_summary, phiu_summary])
    out_csv = TABLES_DIR / "step5_ga_feature_selection.csv"
    summary_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 75)
    print("STEP 5: GENETIC ALGORITHM FEATURE SELECTION SUMMARY")
    print("=" * 75)
    print(summary_df.drop(columns=["selected_features_list"]).to_string(index=False))
    print(f"\nPhishBD_2026 selected ({len(pbd_selected)}): {pbd_selected}")
    print(f"\nPhiUSIIL selected ({len(phiu_selected)}): {phiu_selected}")
    print(f"\nSaved GA results to '{out_csv}' and '{MODELS_DIR / 'ga_selected_features.joblib'}'")


if __name__ == "__main__":
    main()