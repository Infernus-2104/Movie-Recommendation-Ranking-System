"""Build a DOCX/PDF explanation document for the recommendation project."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DOCX = BASE_DIR / "Movie_Recommendation_Ranking_System_Workflow.docx"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_model_results(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(9)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def add_table(document: Document, headers: list[str], rows: list[list[str]], widths: list[float] | None = None):
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    header_cells = table.rows[0].cells
    for index, header in enumerate(headers):
        set_cell_text(header_cells[index], header, bold=True)
        header_cells[index].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            set_cell_text(cells[index], value)

    if widths:
        for row in table.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Inches(width)
    document.add_paragraph()
    return table


def add_heading(document: Document, text: str, level: int = 1) -> None:
    document.add_heading(text, level=level)


def add_body(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text)
    paragraph.paragraph_format.space_after = Pt(6)


def add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.add_run(item)


def add_numbered(document: Document, items: list[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Number")
        paragraph.add_run(item)


def add_code_block(document: Document, lines: list[str]) -> None:
    for line in lines:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.25)
        run = paragraph.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(9)


def apply_styles(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for style_name, size, color in [
        ("Heading 1", 16, RGBColor(46, 116, 181)),
        ("Heading 2", 13, RGBColor(46, 116, 181)),
        ("Heading 3", 12, RGBColor(31, 77, 120)),
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(5)


def add_title_page(document: Document, stats: dict, best_summary: dict) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Movie Recommendation Ranking System")
    run.bold = True
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor(11, 37, 69)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run("Complete Project Workflow and File-by-File Explanation")
    subtitle_run.font.size = Pt(14)
    subtitle_run.font.color.rgb = RGBColor(80, 80, 80)

    document.add_paragraph()
    add_body(
        document,
        "This document explains the full end-to-end workflow of the Python machine learning project. "
        "After reading it, you should understand what data is used, how features are created, how models "
        "are trained and evaluated, how recommendations are ranked, what the Streamlit app displays, and "
        "what each project file is responsible for.",
    )

    rows = [
        ["Dataset", "MovieLens 100K"],
        ["Users", f"{stats['number_of_users']:,}"],
        ["Movies", f"{stats['number_of_movies']:,}"],
        ["Ratings", f"{stats['number_of_ratings']:,}"],
        ["Rating Scale", "1 to 5 stars"],
        ["Best Model", best_summary["best_model"]],
        ["Selection Rule", best_summary["selection_metric"]],
    ]
    add_table(document, ["Project Fact", "Value"], rows, [2.2, 4.0])
    document.add_page_break()


def add_project_overview(document: Document) -> None:
    add_heading(document, "1. Project Purpose")
    add_body(
        document,
        "The project builds a personalized movie recommendation ranking system. It learns from historical "
        "ratings and predicts how a selected user might rate movies they have not rated yet. The system then "
        "sorts those unseen movies by predicted rating and returns the highest-ranked recommendations.",
    )
    add_body(
        document,
        "In simple terms, the project answers this question: for this user, which movies are most likely to "
        "receive the highest rating?",
    )

    add_heading(document, "2. High-Level Workflow")
    add_numbered(
        document,
        [
            "Download and load the MovieLens 100K ratings and movie metadata.",
            "Clean missing values and generate exploratory statistics.",
            "Create user-level and movie-level collaborative filtering features.",
            "Split the ratings data into training and test data.",
            "Train multiple machine learning regression models.",
            "Predict ratings on the test data and compare model performance.",
            "Select the best model automatically using the lowest RMSE.",
            "For a chosen user, predict ratings for unseen movies.",
            "Rank unseen movies by predicted preference score.",
            "Display the Top-K recommendations in the Streamlit app.",
        ],
    )

    add_heading(document, "3. Data Flow Diagram")
    add_code_block(
        document,
        [
            "MovieLens 100K dataset",
            "        |",
            "        v",
            "ratings + movie metadata",
            "        |",
            "        v",
            "cleaning + EDA + feature engineering",
            "        |",
            "        v",
            "train/test split",
            "        |",
            "        v",
            "train ML models -> evaluate metrics -> choose best model",
            "        |",
            "        v",
            "predict unseen movie ratings for a user",
            "        |",
            "        v",
            "rank movies by predicted rating -> Top-K recommendations",
            "        |",
            "        v",
            "Streamlit web app",
        ],
    )


def add_dataset_section(document: Document, stats: dict) -> None:
    add_heading(document, "4. Dataset Used")
    add_body(
        document,
        "The project uses the MovieLens 100K dataset from GroupLens. The ratings table contains user IDs, "
        "movie IDs, explicit ratings, and timestamps. The movie metadata table contains movie IDs and titles.",
    )
    add_table(
        document,
        ["Statistic", "Value"],
        [
            ["Number of users", f"{stats['number_of_users']:,}"],
            ["Number of movies", f"{stats['number_of_movies']:,}"],
            ["Number of ratings", f"{stats['number_of_ratings']:,}"],
            ["Global average rating", str(stats["global_average_rating"])],
        ],
        [2.6, 3.6],
    )

    distribution_rows = [[str(rating), f"{count:,}"] for rating, count in stats["rating_distribution"].items()]
    add_table(document, ["Rating", "Count"], distribution_rows, [2.6, 3.6])


def add_feature_engineering_section(document: Document) -> None:
    add_heading(document, "5. Feature Engineering")
    add_body(
        document,
        "The raw dataset only tells us which user rated which movie and what rating was given. To help the "
        "machine learning models understand behavior, the project creates aggregate collaborative filtering "
        "features from historical ratings.",
    )
    rows = [
        ["user_id", "Identifies the user whose rating is being predicted."],
        ["movie_id", "Identifies the movie being scored."],
        ["user_avg_rating", "Average rating given by that user in the training data."],
        ["user_rating_count", "How many ratings the user has given."],
        ["movie_avg_rating", "Average rating received by that movie in the training data."],
        ["movie_popularity", "Number of ratings received by the movie."],
        ["global_avg_rating", "Average rating across all training ratings."],
    ]
    add_table(document, ["Feature", "Meaning"], rows, [2.1, 4.4])
    add_body(
        document,
        "Important detail: aggregate features are computed from the training split and then applied to the "
        "test split. This prevents the test data from leaking future information into the model.",
    )


def add_modeling_section(document: Document, model_results: list[dict[str, str]], best_summary: dict) -> None:
    add_heading(document, "6. Model Training")
    add_body(
        document,
        "The target variable is the actual rating, from 1 to 5. The models learn to predict this rating from "
        "the engineered user and movie features.",
    )
    add_bullets(
        document,
        [
            "Linear Regression: a simple baseline model that learns a weighted linear relationship.",
            "Decision Tree Regressor: a rule-based model that splits data into rating patterns.",
            "Random Forest Regressor: an ensemble of many decision trees that usually generalizes better.",
            "XGBoost Regressor: a gradient boosting model that builds trees sequentially to reduce errors.",
        ],
    )

    rows = []
    for result in model_results:
        rows.append(
            [
                result["model"],
                f"{float(result['RMSE']):.4f}",
                f"{float(result['MAE']):.4f}",
                f"{float(result['R2']):.4f}",
                f"{float(result['Precision@10']):.4f}",
                f"{float(result['Recall@10']):.4f}",
                f"{float(result['NDCG@10']):.4f}",
            ]
        )
    add_table(
        document,
        ["Model", "RMSE", "MAE", "R2", "Precision@10", "Recall@10", "NDCG@10"],
        rows,
        [1.55, 0.75, 0.75, 0.65, 1.0, 0.9, 0.9],
    )

    metrics = best_summary["metrics"]
    add_body(
        document,
        f"The best model selected by the pipeline is {best_summary['best_model']} because it has the "
        f"lowest RMSE: {metrics['RMSE']:.4f}. RMSE is used as the selection metric because the central task "
        "is rating prediction, and RMSE penalizes larger prediction errors more strongly.",
    )


def add_evaluation_section(document: Document) -> None:
    add_heading(document, "7. Evaluation Metrics")
    rows = [
        ["RMSE", "Measures typical prediction error. Lower is better. Larger errors are penalized more."],
        ["MAE", "Measures average absolute prediction error. Lower is better."],
        ["R2 Score", "Measures how much rating variation the model explains. Higher is better."],
        ["Precision@K", "Among the Top-K recommended movies, measures how many are actually relevant."],
        ["Recall@K", "Among all relevant movies for a user, measures how many appear in the Top-K list."],
        ["NDCG@K", "Rewards placing relevant movies near the top of the ranked recommendation list."],
    ]
    add_table(document, ["Metric", "Meaning"], rows, [1.4, 5.1])


def add_ranking_section(document: Document) -> None:
    add_heading(document, "8. Recommendation Ranking Logic")
    add_body(
        document,
        "The ranking system is used after the best model is trained and saved. For a given user, the project "
        "first finds all movies already rated by that user. Those movies are removed from the candidate set "
        "because the goal is to recommend unseen movies.",
    )
    add_numbered(
        document,
        [
            "Load the saved best model artifact from results/best_model.joblib.",
            "Find all movie IDs in the catalog.",
            "Find movie IDs already rated by the selected user.",
            "Create candidate rows for all unseen movies.",
            "Apply the same feature engineering artifacts used during training.",
            "Predict ratings for every unseen candidate movie.",
            "Clip predictions to the valid 1 to 5 rating range.",
            "Sort by predicted rating in descending order.",
            "Use movie popularity as a tie-breaker when predicted ratings are similar.",
            "Return the Top-K movies with title, predicted rating, and popularity score.",
        ],
    )
    add_body(
        document,
        "This is why the recommendation output is a ranked list, not just a random set of movies. The movie "
        "at rank 1 has the highest predicted preference score for that user.",
    )


def add_outputs_section(document: Document) -> None:
    add_heading(document, "9. Generated Output Files")
    rows = [
        ["results/best_model.joblib", "Saved best model plus feature artifacts, movie metadata, ratings, and results."],
        ["results/model_results.csv", "Final comparison table for all trained models."],
        ["results/best_model_summary.json", "Best model name, selection rule, and winning metrics."],
        ["results/dataset_statistics.json", "Number of users, movies, ratings, and rating distribution."],
        ["results/*_predictions.csv", "Predicted ratings from each trained model on the test split."],
        ["results/rating_distribution.png", "Histogram showing how ratings 1 through 5 are distributed."],
        ["results/model_comparison.png", "Bar chart comparing RMSE, MAE, and R2 across models."],
        ["results/top_popular_movies.png", "Chart showing the most frequently rated movies."],
        ["results/rmse_comparison.png", "Bar chart focused on RMSE comparison."],
    ]
    add_table(document, ["Output", "Purpose"], rows, [2.4, 4.1])

    image_paths = [
        ("Rating Distribution", RESULTS_DIR / "rating_distribution.png"),
        ("Model Comparison", RESULTS_DIR / "model_comparison.png"),
        ("Top Popular Movies", RESULTS_DIR / "top_popular_movies.png"),
        ("RMSE Comparison", RESULTS_DIR / "rmse_comparison.png"),
    ]
    for title, image_path in image_paths:
        if image_path.exists():
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.add_run(title).bold = True
            document.add_picture(str(image_path), width=Inches(5.8))
            document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_app_section(document: Document) -> None:
    add_heading(document, "10. Streamlit Application")
    add_body(
        document,
        "The Streamlit app is the user-facing interface for the trained recommender. It does not retrain the "
        "models. Instead, it loads the saved best model artifact and uses it to generate recommendations.",
    )
    add_bullets(
        document,
        [
            "The user enters a User ID.",
            "The user selects the number of recommendations, usually Top 10.",
            "The app loads ratings and model results from the saved artifact.",
            "The app calls the recommendation function to rank unseen movies.",
            "The app displays movie title, predicted rating, and popularity score.",
            "The app also displays the model leaderboard and saved visualization charts.",
        ],
    )
    add_body(
        document,
        "If the model artifact does not exist, the app shows an error asking the user to run "
        "python -m src.train_models first. That training command must be completed before the web app can "
        "recommend movies.",
    )


def add_commands_section(document: Document) -> None:
    add_heading(document, "11. What Each Command Does")
    rows = [
        ["python -m pip install -r requirements.txt", "Installs the project libraries into the active Python environment."],
        ["python -m src.train_models", "Runs the full pipeline: data loading, EDA, features, training, evaluation, plots, and model saving."],
        ["python -m streamlit run app.py", "Starts the Streamlit web interface using the trained model artifact."],
    ]
    add_table(document, ["Command", "What happens"], rows, [2.7, 3.8])


def add_file_summary_section(document: Document) -> None:
    add_heading(document, "12. File-by-File Explanation")
    rows = [
        [
            "src/data_preprocessing.py",
            "Downloads MovieLens 100K, loads ratings and movies, cleans missing values, generates dataset statistics, creates collaborative filtering features, performs train/test split, applies training features to test/candidate rows, and saves EDA charts.",
        ],
        [
            "src/train_models.py",
            "Main training pipeline. It loads data, builds features, trains Linear Regression, Decision Tree, Random Forest, and XGBoost, saves predictions, computes metrics, chooses the best model by lowest RMSE, saves plots, and writes best_model.joblib.",
        ],
        [
            "src/evaluate.py",
            "Contains all evaluation logic. It computes RMSE, MAE, R2, Precision@K, Recall@K, NDCG@K, and saves model comparison charts.",
        ],
        [
            "src/recommend.py",
            "Contains the recommendation engine. It loads the saved artifact, removes movies already seen by the user, predicts ratings for unseen movies, ranks them, and returns Top-K recommendations.",
        ],
        [
            "app.py",
            "Streamlit application. It loads the trained model artifact, lets the user enter a User ID, displays Top-K recommended movies, predicted ratings, popularity scores, model leaderboard, and saved charts.",
        ],
        [
            "requirements.txt",
            "Lists required Python packages: pandas, numpy, scikit-learn, xgboost, matplotlib, streamlit, and joblib.",
        ],
        [
            "README.md",
            "Project documentation for setup, architecture, models, metrics, outputs, and resume bullet points.",
        ],
        [
            "data/",
            "Stores the downloaded MovieLens 100K zip and extracted dataset files after training is run.",
        ],
        [
            "results/",
            "Stores trained model artifacts, metrics, prediction files, charts, and summaries generated by the pipeline.",
        ],
        [
            "notebooks/",
            "Optional folder reserved for exploratory notebooks. The core implementation is not notebook-only.",
        ],
    ]
    add_table(document, ["File or Folder", "Important Responsibility"], rows, [1.8, 4.7])


def add_final_summary(document: Document) -> None:
    add_heading(document, "13. Final Summary")
    add_body(
        document,
        "This project is a complete machine learning recommendation system. It starts with MovieLens ratings, "
        "turns those ratings into useful user and movie features, trains several models, selects the strongest "
        "rating predictor, and uses that model to rank unseen movies for a selected user. The Streamlit app "
        "makes the trained recommender interactive and easy to demonstrate.",
    )
    add_heading(document, "14. Resume-Ready Explanation")
    add_bullets(
        document,
        [
            "Built an end-to-end movie recommendation ranking system using the MovieLens 100K dataset.",
            "Engineered collaborative filtering features such as user average rating, movie average rating, movie popularity, and user activity count.",
            "Trained and compared Linear Regression, Decision Tree, Random Forest, and XGBoost models for rating prediction.",
            "Selected the best model using RMSE and evaluated recommendation ranking quality using Precision@10, Recall@10, and NDCG@10.",
            "Developed a Streamlit app that generates personalized Top-K movie recommendations with predicted ratings and popularity scores.",
        ],
    )


def build_document() -> None:
    stats = load_json(RESULTS_DIR / "dataset_statistics.json")
    best_summary = load_json(RESULTS_DIR / "best_model_summary.json")
    model_results = load_model_results(RESULTS_DIR / "model_results.csv")

    document = Document()
    apply_styles(document)
    document.core_properties.title = "Movie Recommendation Ranking System Workflow"
    document.core_properties.subject = "Project workflow and file explanation"
    document.core_properties.author = "Codex"

    add_title_page(document, stats, best_summary)
    add_project_overview(document)
    add_dataset_section(document, stats)
    add_feature_engineering_section(document)
    add_modeling_section(document, model_results, best_summary)
    add_evaluation_section(document)
    add_ranking_section(document)
    add_outputs_section(document)
    add_app_section(document)
    add_commands_section(document)
    add_file_summary_section(document)
    add_final_summary(document)

    document.save(OUTPUT_DOCX)
    print(OUTPUT_DOCX)


if __name__ == "__main__":
    build_document()
