"""
Review Sentiment Pipeline — Main Runner
Orchestrates the full NLP analysis: preprocessing, scoring, theme extraction, visualization.
"""

import os
import argparse
import pandas as pd
from preprocessor import preprocess_reviews
from sentiment_scorer import score_sentiments
from theme_extractor import extract_themes
from visualizer import generate_charts

def run_pipeline(input_path, output_dir='results', themes_config=None, summary_only=False):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Loading reviews from {input_path}...")
    df = pd.read_csv(input_path)
    required_cols = ['text']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Input CSV must contain a '{col}' column.")

    print(f"  {len(df)} reviews loaded.")
    print("Preprocessing...")
    df = preprocess_reviews(df)

    print("Scoring sentiment...")
    df = score_sentiments(df)

    print("Extracting themes...")
    themes = extract_themes(df, config_path=themes_config)

    if not summary_only:
        out_path = os.path.join(output_dir, 'sentiment_report.csv')
        df.to_csv(out_path, index=False)
        print(f"  Saved scored reviews to {out_path}")
        generate_charts(df, themes, output_dir)

    print_summary(df, themes)
    return df, themes

def print_summary(df, themes):
    avg = df['sentiment_score'].mean()
    neg_pct = (df['sentiment_score'] < 0).mean() * 100
    print(f"\nSENTIMENT ANALYSIS SUMMARY")
    print("=" * 50)
    print(f"Total reviews: {len(df)}")
    print(f"Avg sentiment: {avg:.2f}")
    print(f"Negative reviews: {neg_pct:.0f}%")
    print("\nTOP THEMES:")
    for i, (theme, data) in enumerate(sorted(themes.items(), key=lambda x: -x[1]['count'])[:5], 1):
        print(f"  {i}. {theme:<30} {data['count']} mentions | avg sentiment: {data['avg_sentiment']:.2f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', default='results')
    parser.add_argument('--themes', help='Path to themes_config.json')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    run_pipeline(args.input, args.output, args.themes, args.summary_only)
