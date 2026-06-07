# semantic-id-movielens

This repository implements Generative Recommendation with Semantic IDs using MovieLens.
The pipeline consists of the following steps:

1. Encode item metadata into item representations
2. Create Semantic IDs from the item representations
3. Train a recommender model using the Semantic IDs

# Preparation
1. Download Data
```
curl -L -o dataset/ml-32m.zip https://files.grouplens.org/datasets/movielens/ml-32m.zip
unzip dataset/ml-32m.zip -d dataset/
```

# Scripts

The same pipeline as the notebooks can be run from the scripts under `src/`.

```bash
uv run python src/encode_content.py
uv run python src/train_rqvae.py
uv run python src/train_gr.py
```

The main artifacts are saved as follows:

```text
dataset/ml-32m/movie.parquet
artifacts/best_rqvae.pt
artifacts/best_generative_recommender.pt
```

## References
- [Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065) by Shashank Rajput, Nikhil Mehta, Anima Singh, Raghunandan H. Keshavan, Trung Vu, Lukasz Heldt, Lichan Hong, Yi Tay, Vinh Q. Tran, Jonah Samost, Maciej Kula, Ed H. Chi, Maheswaran Sathiamoorthy
- [GRID](https://github.com/snap-research/GRID) by snap-research