# SIFT: four-method comparison

Dataset family: Image descriptors. Vector dimension: 128. Distance: L2.

This directory compares B1–B4 on the same dataset, indexed prefixes, query set, metadata predicates and search settings. It contains 160 method-scenario rows (40 scenarios × four methods) and a separate 40-row KNN reference summary. The KNN file reports reference cost; KNN is not included in method ranking. Open one distribution folder to see only its 20 scenarios.

- [Four-method measurements](SIFT_128_METHOD_COMPARISON.csv)
- [KNN reference cost](SIFT_128_KNN_REFERENCE.csv)
- [Shared formulas and definitions](../../../../metrics/METRIC_CATALOG.md)

## Results by metadata distribution

- [Random](./random/DISTRIBUTION_RESULTS.md)
- [Correlated](./correlated/DISTRIBUTION_RESULTS.md)

The method result pages for this dataset also link to both distribution-specific comparisons.

## Method-specific results

- [B1 Exact pre-filter results](../../../../../01_exact_prefilter/sift_128/B1_SIFT_128_RESULTS.md)
- [B2 IVF post-filter results](../../../../../02_ivf_postfilter/sift_128/B2_SIFT_128_RESULTS.md)
- [B3 FAISS bitmap results](../../../../../03_faiss_bitmap/sift_128/B3_SIFT_128_RESULTS.md)
- [B4 PABP results](../../../../../04_pabp/sift_128/B4_SIFT_128_RESULTS.md)
