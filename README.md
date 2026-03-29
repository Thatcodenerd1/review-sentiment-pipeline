# Employee & Customer Review Sentiment Pipeline

An NLP pipeline for analyzing large volumes of unstructured review data — extracting sentiment trends, key themes, and friction points to inform business strategy.

Built from analysis I conducted at Amazon, where I processed 500+ employee reviews from Glassdoor and Indeed to identify first-90-day friction points for 12,000+ employees. The insights directly informed an onboarding strategy playbook.

## What It Does

Takes raw review text (from CSV, Glassdoor, or any unstructured source) and produces:
- **Sentiment scores** at the sentence and review level
- **Theme clustering** — what topics people talk about most (compensation, management, onboarding, tools, etc.)
- **Friction heatmap** — where negative sentiment concentrates by theme
- **Executive summary** — visualized trend charts + written summary ready for leadership

## Pipeline Overview

```
Input: reviews.csv (text, date, rating, source)
         ↓
Preprocessing: tokenization, stopword removal, lemmatization (NLTK)
         ↓
Sentiment Scoring: polarity + subjectivity per sentence (TextBlob)
         ↓
Theme Extraction: TF-IDF keyword extraction → topic clustering
         ↓
Friction Analysis: cross-tab sentiment × theme
         ↓
Output: sentiment_report.csv + theme_chart.png + executive_summary.md
```

## Setup

```bash
pip install pandas nltk textblob matplotlib scikit-learn wordcloud
python -m nltk.downloader punkt stopwords wordnet averaged_perceptron_tagger
```

## Usage

```bash
# Run full pipeline on a CSV of reviews
python pipeline.py --input reviews.csv --output results/

# Run with custom theme keywords (e.g., for a SaaS product)
python pipeline.py --input reviews.csv --themes themes_config.json

# Generate summary report only
python pipeline.py --input reviews.csv --summary-only
```

## Sample Output

```
SENTIMENT ANALYSIS SUMMARY
Total reviews analyzed: 523
Average sentiment score: 0.12 (slightly positive)
Reviews with negative sentiment: 38% (198 reviews)

TOP THEMES BY MENTION FREQUENCY:
  1. Onboarding / First 90 Days   47%
  2. Management & Feedback         33%
  3. Career Growth                 28%
  4. Tooling & Processes           21%
  5. Team Culture                  18%

FRICTION HOTSPOTS (high-frequency + negative sentiment):
  → "Onboarding / First 90 Days" → avg sentiment: -0.31
  → "Tooling & Processes"        → avg sentiment: -0.18
```

## Files

```
review-sentiment-pipeline/
├── pipeline.py              # Main pipeline runner
├── preprocessor.py          # Text cleaning + tokenization
├── sentiment_scorer.py      # TextBlob sentiment analysis
├── theme_extractor.py       # TF-IDF + topic clustering
├── visualizer.py            # Chart generation
├── sample_reviews.csv       # 50-row anonymized sample dataset
├── themes_config.json       # Configurable theme keywords
└── requirements.txt
```

## Real-World Application

At Amazon, I used an early version of this analysis to process 500+ Glassdoor/Indeed reviews for a 12,000-employee population. The output identified "first-90-day onboarding confusion" and "lack of manager check-ins" as the two highest-friction themes — findings that shaped a persona-based onboarding playbook and Learning Ambassador program.

---

*Part of [Mansi More's GTM & Growth Portfolio](https://github.com/Thatcodenerd1/gtm-growth-projects)*
