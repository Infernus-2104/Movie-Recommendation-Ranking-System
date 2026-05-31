"""Create the final PDF workflow guide with ReportLab."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_PDF = BASE_DIR / "Movie_Recommendation_Ranking_System_Workflow.pdf"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def make_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=29,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0B2545"),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubtitleCenter",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=13,
            leading=17,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#555555"),
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#2E74B5"),
            spaceBefore=14,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Subsection",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#1F4D78"),
            spaceBefore=10,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyTextCustom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10.2,
            leading=14,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=11,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CodeBox",
            parent=styles["Code"],
            fontName="Courier",
            fontSize=8.5,
            leading=11,
            leftIndent=12,
            backColor=colors.HexColor("#F4F6F9"),
            borderColor=colors.HexColor("#DADCE0"),
            borderWidth=0.4,
            borderPadding=6,
            spaceAfter=8,
        )
    )
    return styles


def p(text: str, styles, style: str = "BodyTextCustom") -> Paragraph:
    return Paragraph(text, styles[style])


def section(title: str, styles) -> Paragraph:
    return Paragraph(title, styles["Section"])


def bullets(items: list[str], styles) -> ListFlowable:
    return ListFlowable(
        [ListItem(p(item, styles), leftIndent=12) for item in items],
        bulletType="bullet",
        start="circle",
        leftIndent=18,
        bulletFontSize=7,
    )


def numbered(items: list[str], styles) -> ListFlowable:
    return ListFlowable(
        [ListItem(p(item, styles), leftIndent=12) for item in items],
        bulletType="1",
        leftIndent=18,
    )


def table(headers: list[str], rows: list[list[str]], styles, col_widths: list[float]) -> Table:
    data = [[p(header, styles, "Small") for header in headers]]
    for row in rows:
        data.append([p(str(value), styles, "Small") for value in row])
    tbl = Table(data, colWidths=[width * inch for width in col_widths], repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0B2545")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D3E0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawRightString(7.5 * inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


def chart_flowable(title: str, path: Path, styles):
    if not path.exists():
        return []
    return [
        Spacer(1, 6),
        Paragraph(f"<b>{title}</b>", styles["BodyTextCustom"]),
        Image(str(path), width=5.9 * inch, height=3.4 * inch, kind="proportional"),
        Spacer(1, 8),
    ]


def build_pdf() -> None:
    stats = load_json(RESULTS_DIR / "dataset_statistics.json")
    best = load_json(RESULTS_DIR / "best_model_summary.json")
    results = load_csv(RESULTS_DIR / "model_results.csv")
    styles = make_styles()

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=LETTER,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="Movie Recommendation Ranking System Workflow",
        author="Codex",
    )

    story = []
    story.append(p("Movie Recommendation Ranking System", styles, "TitleCenter"))
    story.append(p("Complete Project Workflow and File-by-File Explanation", styles, "SubtitleCenter"))
    story.append(
        p(
            "This PDF explains the full end-to-end machine learning project in plain language. "
            "After reading it, you should understand what happens when the commands run, how the data moves "
            "through the system, how the models are trained, how recommendations are ranked, what the app shows, "
            "and what every important file does.",
            styles,
        )
    )
    story.append(
        table(
            ["Project Fact", "Value"],
            [
                ["Dataset", "MovieLens 100K"],
                ["Users", f"{stats['number_of_users']:,}"],
                ["Movies", f"{stats['number_of_movies']:,}"],
                ["Ratings", f"{stats['number_of_ratings']:,}"],
                ["Rating scale", "1 to 5 stars"],
                ["Best model", best["best_model"]],
                ["Best model RMSE", f"{best['metrics']['RMSE']:.4f}"],
            ],
            styles,
            [2.0, 4.0],
        )
    )
    story.append(PageBreak())

    story.append(section("1. What This Project Is Doing", styles))
    story.append(
        p(
            "The project is a movie recommendation ranking system. It learns from old user ratings and predicts "
            "what rating a user might give to movies they have not rated yet. Then it sorts those unseen movies "
            "from highest predicted rating to lowest predicted rating and returns the Top-K recommendations.",
            styles,
        )
    )
    story.append(
        p(
            "Example: if User 1 has not rated 1,200 movies, the trained model predicts a rating for each of those "
            "1,200 movies. The system then ranks them and shows the movies with the highest predicted scores.",
            styles,
        )
    )

    story.append(section("2. End-to-End Workflow", styles))
    story.append(
        numbered(
            [
                "Download MovieLens 100K if it is not already available.",
                "Load ratings from u.data and movie titles from u.item.",
                "Clean missing values and create exploratory statistics.",
                "Create user and movie interaction features.",
                "Split the data into training and test data.",
                "Train Linear Regression, Decision Tree, Random Forest, and XGBoost models.",
                "Predict ratings on the test set.",
                "Evaluate each model using RMSE, MAE, R2, Precision@10, Recall@10, and NDCG@10.",
                "Select the best model automatically based on lowest RMSE.",
                "Use the best model to rank unseen movies for a chosen user.",
                "Show Top-K recommendations in the Streamlit web app.",
            ],
            styles,
        )
    )

    story.append(section("3. Data Flow", styles))
    story.append(
        p(
            "MovieLens 100K -> ratings and movie metadata -> cleaning and EDA -> feature engineering -> "
            "train/test split -> model training -> evaluation -> best model artifact -> recommendation ranking -> Streamlit app",
            styles,
            "CodeBox",
        )
    )

    story.append(section("4. Dataset Details", styles))
    story.append(
        p(
            "MovieLens 100K contains explicit ratings where each row says that a user rated a movie with a score "
            "from 1 to 5. The project uses u.data for ratings and u.item for movie titles.",
            styles,
        )
    )
    story.append(
        table(
            ["Statistic", "Value"],
            [
                ["Number of users", f"{stats['number_of_users']:,}"],
                ["Number of movies", f"{stats['number_of_movies']:,}"],
                ["Number of ratings", f"{stats['number_of_ratings']:,}"],
                ["Global average rating", str(stats["global_average_rating"])],
            ],
            styles,
            [2.2, 3.8],
        )
    )
    story.append(
        table(
            ["Rating", "Count"],
            [[str(rating), f"{count:,}"] for rating, count in stats["rating_distribution"].items()],
            styles,
            [2.2, 3.8],
        )
    )

    story.append(section("5. Feature Engineering", styles))
    story.append(
        p(
            "The raw data alone has user IDs, movie IDs, and ratings. The project creates extra columns that help "
            "the model understand user behavior and movie popularity.",
            styles,
        )
    )
    story.append(
        table(
            ["Feature", "Why it matters"],
            [
                ["user_id", "Identifies the user whose preference is being predicted."],
                ["movie_id", "Identifies the movie being scored."],
                ["user_avg_rating", "Shows whether the user usually gives high or low ratings."],
                ["user_rating_count", "Shows how active or reliable the user history is."],
                ["movie_avg_rating", "Shows how well the movie is generally liked."],
                ["movie_popularity", "Counts how many ratings the movie has received."],
                ["global_avg_rating", "Baseline average rating across the training data."],
            ],
            styles,
            [1.8, 4.2],
        )
    )
    story.append(
        p(
            "The features are computed from training data and then applied to the test data. This is important "
            "because it avoids leaking test information into the model.",
            styles,
        )
    )

    story.append(section("6. Model Training and Results", styles))
    story.append(
        p(
            "The target variable is the actual rating from 1 to 5. Each model learns to predict that rating from "
            "the engineered features. The final saved run selected Random Forest because it achieved the lowest RMSE.",
            styles,
        )
    )
    story.append(
        table(
            ["Model", "RMSE", "MAE", "R2", "Precision@10", "Recall@10", "NDCG@10"],
            [
                [
                    row["model"],
                    f"{float(row['RMSE']):.4f}",
                    f"{float(row['MAE']):.4f}",
                    f"{float(row['R2']):.4f}",
                    f"{float(row['Precision@10']):.4f}",
                    f"{float(row['Recall@10']):.4f}",
                    f"{float(row['NDCG@10']):.4f}",
                ]
                for row in results
            ],
            styles,
            [1.45, 0.68, 0.68, 0.55, 0.9, 0.82, 0.82],
        )
    )
    story.append(
        p(
            f"Best model: {best['best_model']}. Selection rule: {best['selection_metric']}. "
            f"The winning RMSE is {best['metrics']['RMSE']:.4f}, MAE is {best['metrics']['MAE']:.4f}, "
            f"and NDCG@10 is {best['metrics']['NDCG@10']:.4f}.",
            styles,
        )
    )

    story.append(section("7. What the Evaluation Metrics Mean", styles))
    story.append(
        table(
            ["Metric", "Meaning"],
            [
                ["RMSE", "Typical prediction error. Lower is better. Penalizes large errors more."],
                ["MAE", "Average absolute prediction error. Lower is better."],
                ["R2", "How much rating variation the model explains. Higher is better."],
                ["Precision@10", "How many of the Top 10 recommendations are actually relevant."],
                ["Recall@10", "How many relevant movies are recovered in the Top 10."],
                ["NDCG@10", "Whether relevant movies appear near the top of the ranking."],
            ],
            styles,
            [1.35, 4.65],
        )
    )

    story.append(section("8. Recommendation Ranking Logic", styles))
    story.append(
        numbered(
            [
                "Load results/best_model.joblib.",
                "Take the selected user ID.",
                "Find movies the user has already rated.",
                "Remove those movies from the candidate list.",
                "Create candidate rows for every unseen movie.",
                "Apply the saved feature engineering statistics.",
                "Predict a rating for every unseen movie.",
                "Clip predictions into the valid rating range of 1 to 5.",
                "Sort by predicted rating from highest to lowest.",
                "Return the Top-K rows with movie title, predicted rating, and movie popularity.",
            ],
            styles,
        )
    )
    story.append(
        p(
            "So the recommender does not just display popular movies. It ranks unseen movies according to the "
            "selected user's predicted preference score, with popularity used as useful supporting information.",
            styles,
        )
    )

    story.append(section("9. What the Streamlit App Does", styles))
    story.append(
        bullets(
            [
                "Loads the saved best model artifact.",
                "Lets the user enter a MovieLens User ID.",
                "Lets the user choose how many recommendations to show.",
                "Calls the recommendation function to generate a ranked list.",
                "Displays movie title, predicted rating, and popularity score.",
                "Shows the model leaderboard and saved charts.",
            ],
            styles,
        )
    )
    story.append(
        p(
            "The app requires training to be completed first. If results/best_model.joblib is missing, the app "
            "will ask you to run python -m src.train_models before using the web interface.",
            styles,
        )
    )

    story.append(section("10. Commands and What Happens", styles))
    story.append(
        table(
            ["Command", "What it does"],
            [
                ["python -m pip install -r requirements.txt", "Installs pandas, numpy, scikit-learn, xgboost, matplotlib, streamlit, and joblib."],
                ["python -m src.train_models", "Runs the full ML pipeline and saves the trained model, metrics, predictions, and charts."],
                ["python -m streamlit run app.py", "Starts the web app so a user can request recommendations interactively."],
            ],
            styles,
            [2.45, 3.55],
        )
    )

    story.append(section("11. Generated Outputs", styles))
    story.append(
        table(
            ["Output", "Purpose"],
            [
                ["results/best_model.joblib", "Saved best model plus feature artifacts, ratings, movies, and metrics."],
                ["results/model_results.csv", "Final model comparison table."],
                ["results/best_model_summary.json", "Best model name and winning metrics."],
                ["results/dataset_statistics.json", "Dataset statistics and rating distribution."],
                ["results/*_predictions.csv", "Predictions generated by each model on test data."],
                ["results/*.png", "EDA and model comparison visualizations."],
            ],
            styles,
            [2.15, 3.85],
        )
    )

    story.append(PageBreak())
    story.append(section("12. Visualizations Saved by the Pipeline", styles))
    for flowable in chart_flowable("Rating Distribution", RESULTS_DIR / "rating_distribution.png", styles):
        story.append(flowable)
    for flowable in chart_flowable("Model Comparison", RESULTS_DIR / "model_comparison.png", styles):
        story.append(flowable)
    for flowable in chart_flowable("Top Popular Movies", RESULTS_DIR / "top_popular_movies.png", styles):
        story.append(flowable)
    for flowable in chart_flowable("RMSE Comparison", RESULTS_DIR / "rmse_comparison.png", styles):
        story.append(flowable)

    story.append(PageBreak())
    story.append(section("13. File-by-File Explanation", styles))
    story.append(
        table(
            ["File or folder", "Main responsibility"],
            [
                ["src/data_preprocessing.py", "Downloads/loads data, cleans missing values, creates statistics, creates features, splits train/test data, applies feature artifacts, and saves EDA plots."],
                ["src/train_models.py", "Main training pipeline. Trains all models, stores predictions, computes metrics, selects the best model by RMSE, saves charts, and writes best_model.joblib."],
                ["src/evaluate.py", "Computes RMSE, MAE, R2, Precision@K, Recall@K, and NDCG@K. Also saves model comparison and RMSE charts."],
                ["src/recommend.py", "Loads the trained artifact and implements recommend_movies(user_id, top_k=10). It ranks unseen movies by predicted rating."],
                ["app.py", "Streamlit UI. Takes User ID input and displays Top-K recommendations, predicted ratings, popularity scores, metrics, and charts."],
                ["requirements.txt", "Defines the Python libraries required to run training and the app."],
                ["README.md", "Professional project documentation with setup steps, architecture, metrics, future improvements, and resume bullets."],
                ["data/", "Stores the downloaded MovieLens dataset after training starts."],
                ["results/", "Stores generated predictions, metrics, trained model, and visualizations."],
                ["notebooks/", "Optional folder for exploration. The real implementation is modular Python code, not notebook-only work."],
            ],
            styles,
            [1.65, 4.35],
        )
    )

    story.append(section("14. Final Summary", styles))
    story.append(
        p(
            "This project is complete because it covers the entire ML lifecycle: dataset loading, preprocessing, "
            "EDA, feature engineering, model training, evaluation, best-model selection, recommendation ranking, "
            "visualization, artifact saving, documentation, and an interactive Streamlit application.",
            styles,
        )
    )
    story.append(p("<b>Resume-ready explanation:</b>", styles))
    story.append(
        bullets(
            [
                "Built an end-to-end movie recommendation ranking system using MovieLens 100K.",
                "Engineered collaborative filtering features for users and movies.",
                "Compared Linear Regression, Decision Tree, Random Forest, and XGBoost models.",
                "Selected Random Forest as the best model based on lowest RMSE.",
                "Served personalized Top-K movie recommendations through a Streamlit app.",
            ],
            styles,
        )
    )

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(OUTPUT_PDF)


if __name__ == "__main__":
    build_pdf()
