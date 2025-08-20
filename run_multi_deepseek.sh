epoch=50
seed=0 
dropout=0.05 
model_type=deepseek #multi=llama qwen
base_model=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B #Qwen/Qwen-7B

# model_type=deepseek #multi=llama qwen
# base_model=deepseek-ai/DeepSeek-V3 #Qwen/Qwen-7B
batch_size=256
# if [ "$model_type" -eq 'qwen' ]; then
#     batch_size=128
# else
# batch_size=256
# fi

micro_batch_size=4


#epoch=50 lr=1e3 batch=256 dataset = movie model=deepseek size=1024
epoch=50
lr=1e-3
batch_size=256
sample=1024

# epoch=50 lr=1e3 batch=256 dataset = movie model=deepseek size=5120
epoch=50
lr=1e-3
batch_size=256
micro_batch_size=4
sample=5120
# epoch=50 lr=1e3 batch=256 dataset = game model=deepseek size=2048  调整weight decay直接放大一倍，也放大dropout
epoch=50
lr=1e-3
batch_size=256
micro_batch_size=4
sample=2048
dropout=0.1
CUDA_VISIBLE_DEVICES=0
# # epoch=50 lr=1e3 batch=256 dataset = movie model=deepseek size=5120  调整weight decay直接放大一倍，也放大dropout
# epoch=50
# lr=1e-3
# batch_size=256
# micro_batch_size=4
# sample=5120
# # dropout=0.1
# CUDA_VISIBLE_DEVICES=2

# # epoch=50 lr=1e3 batch=256 dataset = movie model=deepseek size=5120 修改lora_target_modeuls
# epoch=50
# lr=1e-3
# batch_size=256
# micro_batch_size=4
# sample=5120
# # dropout=0.1
# CUDA_VISIBLE_DEVICES=2

# # epoch=50 lr=1e3 batch=256 dataset = movie model=deepseek size=1024  调整了sample数目，这次几乎跟llama参数一样了
# epoch=50
# lr=1e-3
# batch_size=256
# micro_batch_size=4
# sample=1024
# # dropout=0.1
# CUDA_VISIBLE_DEVICES=2

# # epoch=50 lr=1e3 batch=256 dataset = movie model=deepseek size=1024  调整了sample数目，这次几乎跟llama参数一样了
# epoch=50
# lr=1e-3
# batch_size=256
# micro_batch_size=4
# sample=5120
# # dropout=0.1
# CUDA_VISIBLE_DEVICES=2

# # # epoch=50 lr=1e3 batch=256 dataset = game model=qwen size=2048  调整了sample数目，这次几乎跟llama参数一样了
# # model_type=qwen #multi=llama qwen
# # base_model=Qwen/Qwen-7B-Chat #Qwen/Qwen-7B
# # epoch=50
# # lr=1e-3
# # batch_size=256
# # micro_batch_size=4
# # sample=1024
# # dropout=0.05
# # CUDA_VISIBLE_DEVICES=0


# # # epoch=50 lr=1e4 batch=256 dataset = game model=qwen size=2048  调整了sample数目，这次几乎跟llama参数一样了
# # model_type=qwen #multi=llama qwen
# #   #Qwen/Qwen-7B
# # epoch=50
# # lr=1e-4
# # batch_size=256
# # micro_batch_size=4
# # sample=2048
# # dropout=0.05
# # CUDA_VISIBLE_DEVICES=3
# # lora_target_modules='[c_attn,c_proj,w1,w2]'

# # epoch=50 lr=1e3 batch=256 dataset =movie model=deepseek_llama size=1024  调整了sample数目，这次几乎跟llama参数一样了
# model_type=deepseek_llama #multi=llama qwen
# base_model=deepseek-ai/DeepSeek-R1-Distill-Llama-8B #Qwen/Qwen-7B
# epoch=50
# lr=1e-3
# batch_size=256
# micro_batch_size=4
# sample=1024
# # dropout=0.1
# CUDA_VISIBLE_DEVICES=21

# # epoch=50 lr=1e3 batch=256 dataset =movie model=deepseek_llama size=5120  调整了sample数目，这次几乎跟llama参数一样了
# model_type=deepseek_llama #multi=llama qwen
# base_model=deepseek-ai/DeepSeek-R1-Distill-Llama-8B #Qwen/Qwen-7B
# epoch=50
# lr=1e-3
# batch_size=256
# micro_batch_size=4
# sample=5120
# # dropout=0.1
# CUDA_VISIBLE_DEVICES=3


# echo "lr: $lr, dropout: $dropout , seed: $seed,"
# CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES accelerate  launch --main_process_port 29181 train_deepseek.py \
#     --base_model ${base_model} \
#     --train_data_path "[\"./data/movie/train.json\"]" \
#     --val_data_path "[\"./data/movie/valid_5000.json\"]" \
#     --output_dir ./model/movie_${model_type}/${seed}_${sample}_${epoch}_${sample} \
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
#     --seed $seed \
#     --sample $sample 
#     # --resume_from_checkpoint ./model/multi/0_102400_30_102400/checkpoint-4000





# For Game

#epoch=50 lr=1e3 batch=256 dataset = game model=deepseek size=1024
epoch=50
lr=1e-3
batch_size=64
sample=1024
CUDA_VISIBLE_DEVICES=0
micro_batch_size=4
# epoch=50 lr=1e3 batch=256 dataset = game model=deepseek size=2048

epoch=50
lr=1e-3
batch_size=256
micro_batch_size=4
sample=2048
CUDA_VISIBLE_DEVICES=3


# epoch=50 lr=1e3 batch=256 dataset = game model=deepseek size=5120

epoch=50
lr=1e-3
batch_size=256
micro_batch_size=4
sample=5120
CUDA_VISIBLE_DEVICES=3


# epoch=50 lr=1e4 batch=256 dataset = game model=deepseek_llama size=1024  把学习率调低了deropout正常试一下
model_type=deepseek_llama #multi=llama qwen
base_model=deepseek-ai/DeepSeek-R1-Distill-Llama-8B #Qwen/Qwen-7B
epoch=50
lr=1e-3
batch_size=256
micro_batch_size=4
sample=1024
# dropout=0.1
CUDA_VISIBLE_DEVICES=0

# epoch=50 lr=1e4 batch=256 dataset = game model=deepseek_llama size=5120  把学习率调低了deropout正常试一下
model_type=deepseek_llama #multi=llama qwen
base_model=deepseek-ai/DeepSeek-R1-Distill-Llama-8B #Qwen/Qwen-7B
epoch=50
lr=1e-3
batch_size=256
micro_batch_size=4
sample=5120
# dropout=0.1
CUDA_VISIBLE_DEVICES=1


echo "lr: $lr, dropout: $dropout , seed: $seed, CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES accelerate  launch --main_process_port 29516 train_deepseek.py \
    --base_model ${base_model} \
    --train_data_path "[\"./data/game/train.json\"]" \
    --val_data_path "[\"./data/game/valid_5000.json\"]" \
    --output_dir ./model/game_${model_type}/${seed}_${sample}_${epoch}_${sample} \
    --batch_size $batch_size \
    --micro_batch_size 4 \
    --num_epochs $epoch \
    --learning_rate $lr \
    --cutoff_len 512 \
    --lora_r 8 \
    --lora_alpha 32\
      --lora_target_modules '[q_proj,v_proj]' \
    --lora_dropout $dropout \
    --train_on_inputs \
    --group_by_length \
    --seed $seed \
    --sample $sample 


#     # --lora_target_modules "[\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\", \"gate_proj\", \"up_proj\", \"down_proj\"]" \
