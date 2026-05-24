#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- Active config: RankMixer NS tokenizer (no ns_groups.json required) ----
# --use_oot_split: enable Out-of-Time train/valid split based on timestamps
# --bf16: enable bfloat16 mixed-precision training (requires Ampere+ GPU)
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    --use_oot_split \
    --bf16 \
    --patience 3 \
    --full_train \
    --num_epochs 10 \
    --lr 5e-5 \
    --seed 2020 \
    --dense_weight_fids "62,63,64,65,66" \
    --log_dense_weight_fids "89,90,91" \
    --use_temporal_bias \
    --sla_k1 16 \
    --sla_k2 8 \
    --sla_causal \
    "$@"

# ---- Alternative config: GroupNSTokenizer driven by ns_groups.json ----
# Uses feature grouping from ns_groups.json (7 user groups + 4 item groups).
# With d_model=64 and num_ns=12 (7 user_int + 1 user_dense + 4 item_int),
# only num_queries=1 satisfies d_model % T == 0 (T = num_queries*4 + num_ns).
# To switch, comment out the block above and uncomment the block below.
#
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --ns_tokenizer_type group \
#     --ns_groups_json "${SCRIPT_DIR}/ns_groups.json" \
#     --num_queries 1 \
#     --emb_skip_threshold 1000000 \
#     --num_workers 8 \
#     --use_oot_split \
#     --bf16 \
    # --patience 2 \
    # --full_train \
    # --num_epochs 12 \
    # --lr 5e-5 \
    # --seed 2020 \
    # --dense_weight_fids "62,63,64,65,66" \
    # "$@"
