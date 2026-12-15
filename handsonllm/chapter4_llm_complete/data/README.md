# Data

`offline_movie_reviews.csv` has 450 synthetic review-like text examples (225 positive, 225 negative) created for local smoke tests. It is deliberately simple and **not** sourced from Rotten Tomatoes; its metrics are not meaningful benchmarks.

For the chapter dataset, the helper loads the public Hugging Face dataset with `load_dataset("rotten_tomatoes")`.
