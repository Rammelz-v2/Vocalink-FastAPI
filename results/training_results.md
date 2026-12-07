# Next-icon LSTM — training results

Generated 2026-12-07T23:39:57 by `train_lstm.py`.

## Data

| | |
|---|---|
| Icons in vocabulary | 147 |
| Real student sentences (aac_logs) | 0 |
| Seed sentences (hand-written + generated) | 1100 |
| Training sequences (after weighting) | 1100 |
| Distinct sentences | 431 |
| Average sentence length | 3.55 icons |

## Model and training

| | |
|---|---|
| Architecture | Embedding (12) → LSTM (16) → softmax (147) |
| Parameters | 6,148 |
| Optimizer | Adam, lr 0.01, weight decay 0.001, grad clip 5.0 |
| Epochs | 40 |
| Training time (final model) | 57.2 s |
| Weights file size | 48 KB |

## Held-out evaluation

15% of distinct sentences held out, repeated over 5 random splits (seeds 1, 2, 3, 4, 5); mean ± standard deviation. Every position after the first icon is scored; the icon just tapped is never suggested.

| Slice | Positions | Model | Top-1 | Top-3 | MRR |
|---|---|---|---|---|---|
| all | 160 | lstm | 36.0% ± 1.9 | 58.3% ± 3.0 | 0.504 ± 0.019 |
| all | 160 | bigram | 32.2% ± 1.8 | 53.2% ± 3.4 | 0.466 ± 0.020 |
| all | 160 | unigram | 10.0% ± 1.5 | 30.1% ± 2.9 | 0.246 ± 0.015 |
| context = 1 | 65 | lstm | 16.0% ± 3.3 | 45.0% ± 4.4 | 0.332 ± 0.035 |
| context = 1 | 65 | bigram | 14.2% ± 2.4 | 42.3% ± 5.8 | 0.306 ± 0.032 |
| context = 1 | 65 | unigram | 9.2% ± 2.5 | 13.9% ± 3.0 | 0.157 ± 0.027 |
| context >= 2 | 95 | lstm | 49.6% ± 1.7 | 67.3% ± 4.2 | 0.621 ± 0.018 |
| context >= 2 | 95 | bigram | 44.5% ± 1.2 | 60.7% ± 2.7 | 0.576 ± 0.010 |
| context >= 2 | 95 | unigram | 10.6% ± 3.3 | 41.1% ± 3.7 | 0.307 ± 0.026 |
| math | 107 | lstm | 41.8% ± 2.1 | 69.8% ± 4.3 | 0.585 ± 0.017 |
| math | 107 | bigram | 33.8% ± 2.0 | 60.3% ± 3.6 | 0.512 ± 0.017 |
| math | 107 | unigram | 0.0% ± 0.0 | 26.0% ± 2.6 | 0.191 ± 0.004 |
| math answer | 26 | lstm | 22.2% ± 9.7 | 51.2% ± 12.6 | 0.424 ± 0.088 |
| math answer | 26 | bigram | 20.6% ± 6.2 | 29.1% ± 9.4 | 0.345 ± 0.061 |
| math answer | 26 | unigram | 0.0% ± 0.0 | 7.5% ± 10.5 | 0.108 ± 0.021 |
| non-math | 53 | lstm | 24.3% ± 4.1 | 35.6% ± 3.3 | 0.342 ± 0.031 |
| non-math | 53 | bigram | 28.9% ± 2.1 | 39.0% ± 2.4 | 0.375 ± 0.022 |
| non-math | 53 | unigram | 29.9% ± 4.1 | 38.3% ± 4.8 | 0.355 ± 0.044 |

LSTM held-out perplexity: 12.62 ± 1.73

## Training loss (final model)

| Epoch | Loss |
|---|---|
| 1 | 3.5521 |
| 5 | 2.5999 |
| 10 | 2.5153 |
| 15 | 2.4748 |
| 20 | 2.4735 |
| 25 | 2.4655 |
| 30 | 2.4567 |
| 35 | 2.4458 |
| 40 | 2.4389 |

## Sample predictions (final model)

| Icons tapped | Top-3 next icons |
|---|---|
| water | please (84%), no (3%), places_cafeteria (1%) |
| sick | tissue (20%), rest (19%), teacher (15%) |
| tired | need_break (32%), go_a (19%), rest (16%) |
| confused | question (60%), help (34%), show_me (1%) |
| not_understand | show_me (50%), question (15%), repeat (9%) |
| comm_i_want | go_a (24%), people_mom (17%), food (13%) |
| comm_i_like | read (12%), places_gym (12%), activity (9%) |
| people_me | need_break (23%), comm_i_want (11%), done (10%) |
| people_mom | places_home (67%), come_here (16%), places_cafeteria (2%) |
| go_a | places_gym (20%), places_home (9%), places_classroom (9%) |
| sick → go_a | places_home (78%), help (2%), places_bathroom (2%) |
| line_up → go_a | places_hallway (87%), places_home (2%), please (1%) |
| teacher | question (53%), help (32%), come_here (7%) |
| happy → teacher | please (11%), thankyou (6%), comm_friend (4%) |
| sick → teacher | question (55%), help (31%), rest (1%) |
| num_3 → math_plus → num_4 → math_equals | num_9 (19%), num_7 (19%), num_10 (12%) |
| num_8 → math_minus → num_2 → math_equals | num_9 (26%), num_10 (17%), num_7 (17%) |
