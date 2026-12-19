# Mutant log

One row per mutant you found and fixed (see README, "Mutant hunt"). Each explanation is graded:
say what the code did, why that is wrong for this model, and how you caught it (ideally a test
you wrote in `student/my_tests/`).

Each fix is tagged in the code with `# fixed (MUTANTS #n)`. Regression tests are in
`student/my_tests/test_my_mutants.py`, one per row (`test_<n>_...`); each fails with its bug put
back and passes with the fix.

| # | File : function | What the mutant did | Why it is wrong (the concept) | How you caught it (test name) |
|---|---|---|---|---|
| 1 | kv_cache.py : KVCache.append | The return slice ended one slot early after writing the new keys and values. | Attention lost the newest token’s key and value, including its contribution to its own output. | public `test_append_returns_all_cached_tokens`; mine `test_1_append_returns_every_slot` |
| 2 | kv_cache.py : cached_attention | The causal mask aligned the first new query with the first cached key. | After a prefill, the first new query sits at the end of the old prefix. During single-token decoding the mask hid every key except the first. | public `test_single_token_step_matches_full_forward`; mine `test_2_one_token_step_sees_the_whole_cache` |
| 3 | kv_cache.py : cached_attention | The code reshaped the attention output directly from head-major order into a token-by-feature tensor. | For a multi-token chunk, this mixed different time steps into one token’s feature vector. Each token needs the outputs of all its heads side by side. | public `test_multi_token_chunk_after_prefill`; mine `test_3_multi_token_chunk_keeps_heads_apart` |
| 4 | kv_cache.py : forward_with_cache | The code started position IDs at the number of retained cache slots. | Eviction shortens the cache while the sequence keeps growing. Reusing an earlier ID selects the wrong learned position embedding. | mine `test_4_positions_keep_counting_after_eviction` (no public test sees it) |
| 5 | kv_cache.py : forward_with_cache | The cached path sent the final block output directly to the language-model head. | GPT-2 applies its final layer normalization first. Skipping it changes the logits even when every key and value is present. | public `test_single_token_step_matches_full_forward`; mine `test_5_prefill_logits_match_gpt_forward` |
| 6 | kv_cache.py : _next_token | The sampler multiplied the logits by temperature. | A higher temperature should flatten the distribution. Multiplication widened the logit gaps and made the highest-scoring token more likely. | mine `test_6_high_temperature_flattens` (no public test sees it) |
| 7 | kv_cache.py : _next_token | The filter compared every logit with the largest of the top-k values. | With a unique maximum, only one token survived even when k was three. The cutoff belongs at the kth-largest logit. | mine `test_7_top_k_keeps_k_candidates` (no public test sees it) |
| 8 | policy.py : topk_keep | The code inferred the newest absolute position from the number of cache slots minus one. | After eviction, a short cache can hold large absolute positions. That cutoff can protect older entries and crowd out a recent token or a high-scoring one. | public `test_topk_keep_membership`; mine `test_8_recent_means_largest_positions` |
| 9 | policy.py : topk_keep | The recency condition could mark a padding position of −1 as protected. | Protection overwrote the padding penalty with an infinite score, allowing an empty slot to displace a real token. | mine `test_9_padding_never_protected` (no public test sees it) |
