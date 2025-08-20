epoch=5
for seed in 0
do
    for lr in 1e-4
    do
        for dropout in 0.05    
        do
            for sample in 1024
            do
                echo "lr: $lr, dropout: $dropout , seed: $seed,"
                CUDA_VISIBLE_DEVICES=$1 python train.py \
                    --base_model meta-llama/Llama-2-7b-DELETE_ME \
                    --train_data_path "[\"./data/movie/train.json\"]"   \
                    --val_data_path "[\"./data/movie/valid_5000.json\"]" \
                    --output_dir ./model/movie/${seed}_${sample}_epoch_$epoch \
                    --batch_size 128 \
                    --micro_batch_size 4 \
                    --num_epochs $epoch \
                    --learning_rate $lr \
                    --cutoff_len 512 \
                    --lora_r 8 \
                    --lora_alpha 16\
                    --lora_dropout $dropout \
                    --lora_target_modules '[q_proj,v_proj]' \
                    --train_on_inputs \
                    --group_by_length \
                    --seed $seed \
                    --sample $sample 
            done    
        done
    done
done     # --resume_from_checkpoint 'XXX' \
# 'meta-llama/Llama-2-7b-DELETE_ME decapoda-research/llama-7b-DELETE_ME