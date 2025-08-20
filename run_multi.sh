epoch=50
model_type=multi #multi=llama qwen
base_model=meta-llama/Llama-2-7b-DELETE_ME #Qwen/Qwen-7B

# model_type=deepseek #multi=llama qwen
# base_model=deepseek-ai/DeepSeek-V3 #Qwen/Qwen-7B
batch_size=256 #256
micro_batch_size=4 #4
weight_decay=1e-3
seed=0
dropout=0.05



# epoch=50 lr=1e3 batch=256 dataset = game model=llama size=2048
epoch=50
lr=1e-3
batch_size=256
micro_batch_size=4
model_type=multi #multi=llama qwen
base_model=meta-llama/Llama-2-7b-DELETE_ME #Qwen/Qwen-7B
sample=2048





# epoch=50 lr=1e3 batch=256 dataset = game model=llama size=1024
epoch=50
lr=1e-3
batch_size=256
micro_batch_size=4
model_type=multi #multi=llama qwen
base_model=meta-llama/Llama-2-7b-DELETE_ME #Qwen/Qwen-7B
sample=1024

# epoch=50 lr=1e3 batch=256 dataset = movie model=llama size=1024
epoch=50
lr=1e-4
batch_size=256
micro_batch_size=4
model_type=multi #multi=llama qwen
base_model=meta-llama/Llama-2-7b-DELETE_ME #Qwen/Qwen-7B
sample=2048

#test
# epoch=30 lr=1e3 batch=256 dataset = movie model=llama size=1024
epoch=30
lr=1e-4
batch_size=256
micro_batch_size=4
model_type=multi #multi=llama qwen
base_model=meta-llama/Llama-2-7b-DELETE_ME #Qwen/Qwen-7B
sample=2048

# epoch=30 lr=1e3 batch=256 dataset = movie model=llama size=1024
epoch=30
lr=1e-4
batch_size=256
micro_batch_size=4
model_type=multi #multi=llama qwen
base_model=meta-llama/Llama-2-7b-DELETE_ME #Qwen/Qwen-7B
sample=4096


# epoch=30 lr=1e3 batch=256 dataset = movie model=llama size=1024
epoch=30
lr=1e-4
batch_size=256
micro_batch_size=4
model_type=multi #multi=llama qwen
base_model=meta-llama/Llama-2-7b-DELETE_ME #Qwen/Qwen-7B
sample=7440

if [ "$model_type" -eq 'qwen' ]; then
    batch_size=128
else
batch_size=256
fi


# For Movielens
for seed in 0 
do
    for lr in 1e-4
    do
        for dropout in 0.05    
        do
            for sample in ${sample}
            # for sample in 102400
            # for sample in -1
            do
                echo "lr: $lr, dropout: $dropout , seed: $seed,"
                CUDA_VISIBLE_DEVICES=3 accelerate  launch --main_process_port 29512 train.py \
                    --base_model ${base_model} \
                    --train_data_path "[\"./data/movie/train.json\"]" \
                    --val_data_path "[\"./data/movie/valid_5000.json\"]" \
                    --output_dir ./model/${model_type}/${seed}_${sample}_${epoch}_${sample} \
                    --batch_size $batch_size \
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
                    # --resume_from_checkpoint ./model/multi/0_102400_30_102400/checkpoint-4000

            done    
        done
    done
done





# echo "lr: $lr, dropout: $dropout , seed: $seed,"
# CUDA_VISIBLE_DEVICES=1 accelerate  launch --main_process_port 29592 train.py \
#     --base_model ${base_model} \
#     --train_data_path "[\"./data/game/train.json\"]" \
#     --val_data_path "[\"./data/game/valid_5000.json\"]" \
#     --output_dir ./model/game_${model_type}/${seed}_${sample}_${epoch}_${sample}_256batch_1e3_wd \
#     --batch_size $batch_size \
#     --micro_batch_size $micro_batch_size \
#     --num_epochs $epoch \
#     --learning_rate $lr \
#     --cutoff_len 512 \
#     --lora_r 8 \
#     --lora_alpha 16\
#     --lora_dropout $dropout \
#     --lora_target_modules '[q_proj,v_proj]' \
#     --train_on_inputs \
#     --group_by_length \
#     --weight_decay $weight_decay \
#     --seed $seed \
#     --sample $sample 
#     # --resume_from_checkpoint ./model/multi/0_102400_30_102400/checkpoint-4000

   