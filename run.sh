#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

# model="Qwen/Qwen2.5-Math-7B"
model="../outputs.FLD-RL/01.train.py/2025-06-18.chat_template.7B__no_curriculum.step/cht_tmplt=Qwen2.5_think/dtst_nm=2025-06-07.FLD-RL__steps--10-10__ref--0.03/entrpy_cff=0.001/frm_scrtch=False/gp_mmry_utlztn=0.3/grdnt_chckpntng=True/kl_cf=0.001/lrnng_rt=1e-06/mx_prmpt_lngth=1500/mx_rspns_lngth=2500/mn_btch_sz=32/mdl_nm=2025-06-18.chat_template.7B/n_rllt=16/offld=True/sd=0/stps=5000/tmprtr=1.0/actor/global_step_1300"

# for seed in 0 1; do
for seed in 1; do
    python main.py \
        --output_dir ./tmp.ours \
        --model ${model} \
        --task "custom|aime24|0|0" \
        --temperature 0.8 \
        --top_p 0.9 \
        --seed ${seed} \
        --max_new_tokens 4096 \
        --max_model_length 4096 \
        --custom_tasks_directory lighteval_tasks.py \
        --use_chat_template
done
