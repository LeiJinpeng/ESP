# Dataset Directory

This directory contains the datasets used for training and evaluating the models.

## Datasets

The project supports three public datasets for collaborative filtering:

1. **yelp2018** - Yelp reviews dataset
2. **gowalla** - Gowalla location-based social network dataset  
3. **amazon-book** - Amazon book reviews dataset

## Data Format

Each dataset is organized in the following structure:

```text
dataset_name/
├── train.txt    # Training data
└── test.txt     # Test data
```

Data files are formatted as:

```text
user_id item_id1 item_id2 item_id3 ...
```

Each line represents a user and the items they have interacted with. The first number is the user ID, followed by space-separated item IDs.

## Dataset Statistics

| Dataset     | Users  | Items  | Interactions | Density   |
|-------------|--------|--------|--------------|-----------|
| Gowalla     | 29,858 | 40,981 | 1,027,370    | 0.00084   |
| Yelp2018    | 31,668 | 38,048 | 1,561,406    | 0.00130   |
| Amazon-Book | 52,643 | 91,599 | 2,984,108    | 0.00062   |
