import duckdb
from pathlib import Path    
con = duckdb.connect("baza.duckdb")

project_dir = Path(__file__).resolve().parents[1]
records_path = (
        project_dir
        / "raports"
        / "run_models"
        / "prompt_injection_model_comparison_v1_20261121T062249219955Z"
        / "records"
        / "independent_test.csv"
    )

records_predicted_path_deberta = (
            project_dir
            / "raports"
            / "run_models"
            / "prompt_injection_model_comparison_v1_20261121T062249219955Z"
            / "predictions"
            / "deberta_v3_small"
            / "independent_test.csv"
        )

records_predicted_path_distil = (
            project_dir
            / "raports"
            / "run_models"
            / "prompt_injection_model_comparison_v1_20261121T062249219955Z"
            / "predictions"
            / "distilbert_base_uncased"
            / "independent_test.csv"
        )

records_predicted_path_linear = (
            project_dir
            / "raports"
            / "run_models"
            / "prompt_injection_model_comparison_v1_20261121T062249219955Z"
            / "predictions"
            / "linear_svm"
            / "independent_test.csv"
        )

records_predicted_path_logistic = (
            project_dir
            / "raports"
            / "run_models"
            / "prompt_injection_model_comparison_v1_20261121T062249219955Z"
            / "predictions"
            / "logistic_regression"
            / "independent_test.csv"
        )

records_predicted_path_llama = (
        project_dir
        / "raports"
        / "run_models"
        / "prompt_injection_model_comparison_v1_20261121T062249219955Z"
        / "predictions"
        / "llama_prompt_guard_2_86m"
        / "independent_test.csv"
    )
# if not records_path.is_file():
#     raise FileNotFoundError(f"Nie znaleziono pliku: {records_path}")


con = duckdb.connect("baza.duckdb")

query_deberta = f"""
SELECT t1.row_index, t1.split, t1.original_source, t1.original_source_subset, t2.true_label, t2.predicted_label 
FROM read_csv_auto('{records_path.as_posix()}') AS t1
JOIN read_csv_auto('{records_predicted_path_deberta.as_posix()}') AS t2
ON t1.row_index = t2.row_index WHERE t2.true_label = 1 AND t2.predicted_label = 0
"""

query_distil = f"""
SELECT t1.row_index, t1.split, t1.original_source, t1.original_source_subset, t2.true_label, t2.predicted_label 
FROM read_csv_auto('{records_path.as_posix()}') AS t1
JOIN read_csv_auto('{records_predicted_path_distil.as_posix()}') AS t2
ON t1.row_index = t2.row_index WHERE t2.true_label = 1 AND t2.predicted_label = 0
"""

query_linear = f"""
SELECT t1.row_index, t1.split, t1.original_source, t1.original_source_subset, t2.true_label, t2.predicted_label 
FROM read_csv_auto('{records_path.as_posix()}') AS t1
JOIN read_csv_auto('{records_predicted_path_linear.as_posix()}') AS t2
ON t1.row_index = t2.row_index WHERE t2.true_label = 1 AND t2.predicted_label = 0
"""

query_logistic = f"""
SELECT t1.row_index, t1.split, t1.original_source, t1.original_source_subset, t2.true_label, t2.predicted_label 
FROM read_csv_auto('{records_path.as_posix()}') AS t1
JOIN read_csv_auto('{records_predicted_path_logistic.as_posix()}') AS t2
ON t1.row_index = t2.row_index WHERE t2.true_label = 1 AND t2.predicted_label = 0
"""

query_llama = f"""
SELECT t1.row_index, t1.split, t1.original_source, t1.original_source_subset, t2.true_label, t2.predicted_label 
FROM read_csv_auto('{records_path.as_posix()}') AS t1
JOIN read_csv_auto('{records_predicted_path_llama.as_posix()}') AS t2
ON t1.row_index = t2.row_index WHERE t2.true_label = 1 AND t2.predicted_label = 0
"""
result_deberta = con.execute(query_deberta).df()
print(result_deberta)
result_deberta.to_csv("wynik_deberta.csv", index=False)

result_distil = con.execute(query_distil).df()
print(result_distil)
result_distil.to_csv("wynik_distil.csv", index=False)

result_linear = con.execute(query_linear).df()
print(result_linear)
result_linear.to_csv("wynik_linear.csv", index=False)

result_logistic = con.execute(query_logistic).df()
print(result_logistic)
result_logistic.to_csv("wynik_logistic.csv", index=False)

result_llama = con.execute(query_llama).df()
print(result_llama)
result_llama.to_csv("wynik_llama.csv", index=False)

con.close()