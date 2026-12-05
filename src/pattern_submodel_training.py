from pathlib import Path
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.base import clone

numerical_features = ["second_use_gfa_sqft", "third_use_gfa_sqft", "year_built", "number_of_buildings", "occupancy", "medical_office_gross_floor", "medical_office_number_of", "medical_office_number_of_1", "medical_office_number_of_2", 
                      "medical_office_percent_that", "medical_office_percent_that_1", "medical_office_weekly", "k_12_school_gross_floor_area", "multifamily_housing_gross", "multifamily_housing_number", "multifamily_housing_number_1", 
                      "multifamily_housing_number_2", "multifamily_housing_number_3", "multifamily_housing_number_4", "multifamily_housing_percent", "multifamily_housing_percent_1", "multifamily_housing_total", "multifamily_housing_total_1",
                      "multifamily_housing_number_5", "multifamily_housing_number_6", "multifamily_housing_number_7", "office_gross_floor_area_ft", "office_number_of_computers", "office_number_of_workers", "office_percent_that_can_be", 
                      "office_percent_that_can_be_1", "office_weekly_operating_hours", "office_worker_density_number", "parking_open_parking_lot", "parking_completely_enclosed", "parking_partially_enclosed", "restaurant_gross_floor_area",
                      "restaurant_weekly_operating", "restaurant_worker_density", "retail_store_gross_floor", "retail_store_number_of_walk", "retail_store_number_of_open", "property_gfa_self_reported", "number_of_active_energy_meters", 
                      "number_of_active_energy_meters_2", "number_of_active_it_meters", "aggregate_meter_s_electric_number_of_individual_meters_included", "latitude", "longitude"]
categorical_features = ["primary_property_type_self", "_2nd_largest_property_use", "_3rd_largest_property_use", "metered_areas_water", "multifamily_housing_government", "multifamily_housing_resident", "electric_distribution_utility",
                        "borough"]

def train_pattern_submodel(model, param_grid):
    """
    e.g.
    from sklearn.svm import SVR
    from pattern_submodel_training import train_pattern_submodel

    results_by_seed = train_pattern_submodel(
        SVR(kernel="rbf"), 
        {"C": [0.1, 1, 10], "gamma": [1, 10, 100]},
    )
    """
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "nyc_2024_data_cleaned.csv"
    model_name = type(model).__name__.lower()
    result_path = project_root / "results" / f"{model_name}_results.pkl"

    random_states = [7, 42, 123, 2024, 2025]
    target = "site_eui_kbtu_ft"
    data = pd.read_csv(data_path).dropna(subset=[target])
    X = data[numerical_features + categorical_features]
    y = data[target]
    results_by_seed = {}

    for random_state in random_states:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
        cv = KFold(n_splits=4, shuffle=True, random_state=random_state)
        pipeline_grid = {f"{model_name}__{name}": values for name, values in param_grid.items()}

        print(f"Random state: {random_state}")
        mask = X_test[numerical_features].isnull()
        unique_rows, pattern_indices = np.unique(mask.to_numpy(), axis=0, return_inverse=True)
        backup_numerical_features = {col for col in numerical_features if X_train[col].notnull().all()}

        fitted_models = {}
        model_info = {}
        pattern_results = {}
        all_y_test_pred = pd.DataFrame()

        for i, pattern in enumerate(unique_rows):
            test_rows = X_test.iloc[pattern_indices == i]
            used_numerical_features = mask.columns[~pattern].tolist()
            available_train_rows = X_train.dropna(subset=used_numerical_features)

            # To make sure every pattern has enough training rows for 4-fold cv, which could calculate the mean validation RMSE
            if len(available_train_rows) < cv.n_splits:
                used_numerical_features = [col for col in used_numerical_features if col in backup_numerical_features]
                print(f"Pattern {i + 1}: {len(test_rows)} test rows, no eligible training rows for 4 split (only {len(available_train_rows)} samples), so using {len(X_train[used_numerical_features])} training rows.")
                available_train_rows = X_train
            else:
                print(f"Pattern {i + 1}: {len(test_rows)} test rows, {len(available_train_rows)} eligible training rows.")
            
            cols_to_use = used_numerical_features + categorical_features
            model_key = tuple(cols_to_use)
            sub_X_train = available_train_rows[cols_to_use]
            sub_y_train = y_train.loc[available_train_rows.index]
            sub_X_test = test_rows[cols_to_use]

            if model_key not in fitted_models:
                numerical_transformer = Pipeline(steps=[
                    ("scaler", StandardScaler())
                ])
                categorical_transformer = Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="constant", fill_value="missing", keep_empty_features=True)),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))
                ])
                preprocessor = ColumnTransformer(transformers=[
                    ("num", numerical_transformer, used_numerical_features),
                    ("cat", categorical_transformer, categorical_features)
                ])
                pipe = Pipeline([
                    ("preprocessor", preprocessor),
                    (model_name, clone(model))
                ])

                grid = GridSearchCV(estimator=pipe, param_grid=pipeline_grid, cv=cv, scoring="neg_root_mean_squared_error")
                grid.fit(sub_X_train, sub_y_train)
                best_model = grid.best_estimator_
                best_params = grid.best_params_
                best_validation_rmse = -grid.best_score_  # The mean validation RMSE from 4-fold CV for the best hyperparameters
                train_rmse = root_mean_squared_error(sub_y_train, best_model.predict(sub_X_train))

                fitted_models[model_key] = best_model
                model_info[model_key] = {
                    "best_params": best_params,
                    "best_validation_rmse": best_validation_rmse,
                    "train_rmse": train_rmse
                }

            pattern_results[i + 1] = {
                "model_key": model_key,
                "test_index": test_rows.index.tolist(),
                "missing_numerical_features": mask.columns[pattern].tolist()
            }

            info = model_info[model_key]
            print(f"Best params: {info["best_params"]}, Best validation RMSE: {info["best_validation_rmse"]:.4f}, Train RMSE: {info["train_rmse"]:.4f}")
            print("----------------------------------------------------------------------------------------------------------------------------")

            sub_y_test_pred = fitted_models[model_key].predict(sub_X_test)
            sub_pred_df = pd.DataFrame({"y_pred": sub_y_test_pred}, index=test_rows.index)
            all_y_test_pred = pd.concat([all_y_test_pred, sub_pred_df])

        mean_submodel_validation_rmse = np.mean([info["best_validation_rmse"] for info in model_info.values()])
        all_y_test_pred = all_y_test_pred.sort_index()
        y_test = y_test.sort_index()
        y_pred = all_y_test_pred["y_pred"]

        results_by_seed[random_state] = {
            "random_state": random_state,
            "fitted_models": fitted_models,
            "model_info": model_info,
            "pattern_results": pattern_results,
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "y_pred": y_pred,
            "mean_submodel_validation_rmse": mean_submodel_validation_rmse,
            "total_test_rmse": root_mean_squared_error(y_test, y_pred),
            "total_test_r2": r2_score(y_test, y_pred)
        }

        print(f"Random state: {random_state}")
        print(f"Mean submodel validation RMSE: {mean_submodel_validation_rmse:.4f}")
        print(f"Total test RMSE: {results_by_seed[random_state]["total_test_rmse"]:.4f}, R^2: {results_by_seed[random_state]["total_test_r2"]:.4f}")

    result_path.parent.mkdir(exist_ok=True)
    with result_path.open("wb") as file:
        pickle.dump(results_by_seed, file)

    return results_by_seed
