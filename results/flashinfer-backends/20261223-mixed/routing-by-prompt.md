Share of a batch's tokens that the busiest expert receives; one row of the count is one batch at one layer.

| Batch | Count | Lowest | 10th pct. | Median | 90th pct. | Highest | Experts reached (median) |
|---|---|---|---|---|---|---|---|
| One document, 7,616 tokens, all categories | 3,200 | 14% | 30% | 50% | 80% | 99% | 225 |
| Code Repository Understanding / Code repo QA | 160 | 16% | 24% | 35% | 57% | 79% | 246 |
| Long In-context Learning / Many-shot learning | 160 | 22% | 29% | 43% | 65% | 74% | 229 |
| Long In-context Learning / New language translation | 160 | 18% | 31% | 55% | 83% | 96% | 225 |
| Long In-context Learning / User guide QA | 160 | 18% | 31% | 46% | 75% | 98% | 230 |
| Long Structured Data Understanding / Knowledge graph reasoning | 160 | 31% | 36% | 56% | 82% | 96% | 210 |
| Long Structured Data Understanding / Table QA | 160 | 19% | 28% | 40% | 68% | 92% | 226 |
| Long-dialogue History Understanding / Agent history QA | 160 | 23% | 29% | 42% | 65% | 81% | 237 |
| Long-dialogue History Understanding / Dialogue history QA | 160 | 16% | 25% | 36% | 50% | 66% | 231 |
| Multi-Document QA / Academic | 160 | 14% | 33% | 53% | 75% | 90% | 231 |
| Multi-Document QA / Financial | 160 | 20% | 30% | 46% | 74% | 99% | 222 |
| Multi-Document QA / Governmental | 160 | 17% | 32% | 53% | 79% | 95% | 220 |
| Multi-Document QA / Legal | 160 | 18% | 38% | 57% | 85% | 96% | 218 |
| Multi-Document QA / Multi-news | 160 | 22% | 35% | 61% | 87% | 99% | 221 |
| Single-Document QA / Academic | 160 | 14% | 33% | 53% | 78% | 97% | 229 |
| Single-Document QA / Detective | 160 | 24% | 38% | 59% | 88% | 98% | 220 |
| Single-Document QA / Event ordering | 160 | 24% | 33% | 49% | 71% | 87% | 224 |
| Single-Document QA / Financial | 160 | 16% | 32% | 50% | 79% | 91% | 222 |
| Single-Document QA / Governmental | 160 | 16% | 33% | 54% | 80% | 94% | 222 |
| Single-Document QA / Legal | 160 | 27% | 41% | 64% | 85% | 99% | 221 |
| Single-Document QA / Literary | 160 | 23% | 42% | 68% | 92% | 97% | 213 |
| GSM8K questions, 2,048 tokens | 480 | 26% | 34% | 55% | 83% | 95% | 207 |
| 256-token pieces of documents, 2,048 tokens | 480 | 13% | 17% | 25% | 42% | 62% | 231 |
| GSM8K questions, 7,616 tokens | 480 | 27% | 35% | 56% | 83% | 95% | 224 |
| 256-token pieces of documents, 7,616 tokens | 480 | 12% | 15% | 22% | 41% | 62% | 248 |

Batches kept (layer, busiest expert's share): math_2048 (layer 14, 55%), mixed_2048 (layer 1, 25%), mixedeven_2048 (layer 16, 16%), math_7616 (layer 14, 56%), mixed_7616 (layer 6, 22%), mixedeven_7616 (layer 8, 14%)
