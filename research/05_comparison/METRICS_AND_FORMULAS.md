# Algorithm and measurement formulas

## Filtered vector search

Let $x_i \in \mathbb{R}^d$ be the vector on row $i$, $q$ the query, $g(i)$ the category code for row $i$, and $F$ the set of allowed categories. The eligible set is $E=\{i:g(i)\in F\}$.

For squared Euclidean distance, rank by ascending $d(q,x_i)=\sum_{j=1}^{d}(q_j-x_{ij})^2$. For inner product, rank by descending $s(q,x_i)=\sum_{j=1}^{d}q_j x_{ij}$. If both vectors have unit norm, inner product equals cosine similarity. PABP and B1 break score ties by ascending row ID. FAISS can use a different tie order.

During IVF construction, FAISS trains `nlist` centroids on a seeded sample. It assigns each vector to the best centroid under the index metric and places the row ID in that centroid's list. For a query, $L(q)$ is the set of the `nprobe` best centroids under the same metric. FAISS supplies both operations.

| Method | IDs ranked or filtered |
| --- | --- |
| B1 · Exact pre-filter | Rank all $i\in E$ and return the best $k$. This gives the ground truth $G(q)$. |
| B2 · IVF post-filter | Retrieve up to `candidate_budget` scored candidates from $L(q)$ without a predicate. Filter by $E$ and return the first $k$ remaining candidates. |
| B3 · FAISS bitmap | Pack the Boolean array $[\mathbf{1}(i\in E)]_i$ into an ID bitmap. Rank eligible IDs in $L(q)$ and return up to $k$. |
| B4 · PABP | Skip incompatible blocks in $L(q)$, check the categories of IDs in surviving blocks, score eligible IDs and return up to $k$. |

## Block summaries

Split each inverted list into consecutive blocks of at most $B$ IDs, where $B$ is `block_size`. For block $b$ and allowed categories $F$, compute

$$
M_b=\bigvee_{i\in b}(1\ll g(i)),\qquad
A_F=\bigvee_{c\in F}(1\ll c).
$$

$\bigvee$ denotes bitwise OR. PABP skips $b$ when $M_b\mathbin{\&}A_F=0$. This test is exact for block eligibility because each set bit represents a category present in the block. Blocks with a nonzero intersection can still contain ineligible IDs, so PABP checks each row in those blocks. $M_b$ depends only on the index, block size and category column. One unsigned 64-bit word represents up to 64 distinct categories.

For `CT = 0` and `MRI = 1`, a CT filter yields $A_F=01_2$.

| Block | Categories | $M_b$ | $M_b\mathbin{\&}A_F$ | Action |
| --- | --- | --- | --- | --- |
| A | CT, MRI, CT | $11_2$ | $01_2$ | Check IDs |
| B | MRI, MRI, MRI | $10_2$ | $00_2$ | Skip |
| C | MRI, MRI, CT | $11_2$ | $01_2$ | Check IDs |

[Implementation](../../src/04_pabp/pabp/categorical_blocks.py)

## Experimental predicates

For prefix size $N$ and target selectivity $s$, set $m=\operatorname{round}(Ns)$ and select the $m$ smallest scores in the prefix, breaking ties by row ID. For random metadata, each row receives a seeded uniform pseudorandom score. For correlated metadata, the score is $x_i^{\mathsf T}u$, where $u$ is a seeded random unit direction. The realized selectivity is $m/N$. With $r$ selectivity levels in the sweep, the categorical code for row $i$ is $\sum_{j=0}^{r-1}2^j\mathbf{1}(i\in E_j)$. Each predicate then selects all category codes containing its membership bit. The runner builds these workload predicates from the vectors. Direct queries use the supplied category values. [Predicate generation](../05_comparison/scalability_inputs.py) · [Predicate encoding](../05_comparison/benchmark_cases.py)

## Measurement formulas

Let $R_t$ be the result IDs for timed search $t$, $G_t$ the IDs from B1, $K_t=\min(k,|E_t|)$, and $T$ the total number of timed calls for a method and scenario, including query repetitions.

| Measurement | Calculation |
| --- | --- |
| Filtered Recall@10 | $\lvert R_t\cap G_t\rvert/K_t$, with $k=10$ in the benchmark. |
| Completeness | $\lvert R_t\rvert/K_t$. Both quality metrics are recorded as 1 for empty eligible sets. |
| Mean quality or work | $\frac{1}{T}\sum_{t=1}^{T} x_t$ for the corresponding per-call value. |
| Latency | $\ell_t=\max(1,t_{end,ns}-t_{start,ns})/10^6$ milliseconds, measured around the search call. |
| p50 and p95 latency | Sort latencies in ascending order using zero-based indices. For $p=0.50$ or $0.95$, use $h=(T-1)p$, $a=\lfloor h\rfloor$, $b=\lceil h\rceil$. Return $\ell_{(a)}+(h-a)(\ell_{(b)}-\ell_{(a)})$. |
| Sequential QPS | $1000T/\sum_t\ell_t$ for latency measured in milliseconds. |
| B1 IDs examined | $\lvert E_t\rvert$. |
| B2 IDs examined | Count of valid, unfiltered result IDs returned by FAISS and tested against the predicate. IVF can score more IDs internally. |
| B3 IDs examined | $\sum_{l\in L(q)}\lvert l\rvert$. This is estimated from probed list lengths. |
| B4 IDs examined | $\sum_{b\text{ in probed lists}}\lvert b\rvert\mathbf{1}(M_b\mathbin{\&}A_F\ne0)$. |
| Blocks skipped and skip fraction | $S_t=\sum_b\mathbf{1}(M_b\mathbin{\&}A_F=0)$ over probed blocks. Report $\operatorname{mean}(S_t)$ and $\sum_t S_t/\sum_t V_t$, where $V_t$ counts all blocks probed on call $t$. |
| Paired B3/B4 comparison | Latency ratio $p_x(\mathrm{B3})/p_x(\mathrm{B4})$, recall or completeness difference $\mathrm{B4}-\mathrm{B3}$, and avoided ID fraction $1-\overline{I}_{\mathrm{B4}}/\overline{I}_{\mathrm{B3}}$ when $\overline{I}_{\mathrm{B3}}>0$. |
| Result agreement | $\frac{1}{T}\sum_t\mathbf{1}(R_{\mathrm{B3},t}=R_{\mathrm{B4},t})$ using unordered ID sets. |

Build and preparation time fields are end minus start in seconds for IVF training and add, list ID copying, category preparation, bitmap assembly, or building block summaries. Shared builds are recorded on each case that uses them. Peak resident memory is the operating system's maximum RSS for the process, converted to bytes. The FAISS index size counts bytes in its serialized stream. Copied IDs use $8N$ bytes, the categorical code array uses $N$ bytes, the ID bitmap payload uses $\lceil N/8\rceil$ bytes, and block summaries use $8\sum_l\lceil |l|/B\rceil$ bytes. Python wrapper memory is estimated separately with shallow object sizes. [Timing and counters](../05_comparison/benchmark_cases.py) · [Aggregation](../05_comparison/summarize.py) · [Paired comparisons](../05_comparison/experiment_suite.py)
