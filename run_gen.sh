








# For Game



# running single taDELETE_ME

start_taDELETE_ME=$2
end_taDELETE_ME=$2
taDELETE_MEs=16

epoch=50
sample=10240

total_lines=$(wc -l < "$item_path")
lines_per_taDELETE_ME=$((total_lines / taDELETE_MEs))
type=multi
base_model='meta-llama/Llama-2-7b-DELETE_ME'
start_idx=0

echo "Total lines: $total_lines"
echo "Lines per part: $lines_per_taDELETE_ME"


# movie llama
base_model="meta-llama/Llama-2-7b-DELETE_ME"
lora_weights="./model/multi/0_2048_50_2048"
item_path="./data/movie/movies.dat"
item_distribution="./data/movie/train.csv"
start_idx=-1
end_idx=-1
output_itemid_dir="./item_distribution/0_1024_50/item_id.json"
output_logits_dir="./item_distribution/0_1024_50/logits_all.json"
output_pro_dir="./item_distribution/0_1024_50/probability_all.json"
training_path="./data/movie/train.csv"



# # game llama
# base_model="meta-llama/Llama-2-7b-DELETE_ME"
# lora_weights="./model/game_multi/0_2048_50_2048_256batch_1e3"
# item_path="./data/game/title_id_game"
# item_distribution="./data/game/train.csv"
# start_idx=-1
# end_idx=-1
# output_itemid_dir="./item_distribution/game_llama/0_2048_50_game_llama/item_id.json"
# output_logits_dir="./item_distribution/game_llama/0_2048_50_game_llama/logits_all.json"
# output_pro_dir="./item_distribution/game_llama/0_2048_50_game_llama/probability_all.json"
# training_path="./data/game/train.csv"



# game qwen
# base_model="Qwen/Qwen2-7B"
# lora_weights="/home/data2/xiaoyu/exp_test/BIGRec/Axolo/axolotl/outputs/qwen_game_5000_2048_1e3_8bit_50/"
# item_path="./data/game/title_id_game"
# item_distribution="./data/game/train.csv"
# start_idx=-1
# end_idx=-1
# output_itemid_dir="./item_distribution/qwen_game//item_id.json"
# output_logits_dir="./item_distribution/qwen_game//logits_all.json"
# output_pro_dir="./item_distribution/qwen_game//probability_all.json"
training_path="./data/game/train.csv"

#  movie qwen
base_model="Qwen/Qwen2-7B"
lora_weights="/home/data2/xiaoyu/exp_test/BIGRec/Axolo/axolotl/outputs/qwen_movie_5000_2048_1e3_8bit_50/"
item_path="./data/movie/movies.dat"
item_distribution="./data/movie/train.csv"
start_idx=-1
end_idx=-1
output_itemid_dir="./item_distribution/qwen_movie//item_id.json"
output_logits_dir="./item_distribution/qwen_movie///logits_all.json"
output_pro_dir="./item_distribution/qwen_movie///probability_all.json"
training_path="./data/movie/train.csv"

# base_model="meta-llama/Llama-2-7b-DELETE_ME"
# lora_weights="./model/game_multi/0_2048_50_2048_256batch_1e3"
# item_path="./data/game/title_id_game"
# item_distribution="./data/game/train.csv"
# start_idx=-1
# end_idx=-1
# output_itemid_dir="./item_distribution/game_llama/0_2048_50_game_llama/item_id.json"
# output_logits_dir="./item_distribution/game_llama/0_2048_50_game_llama/logits_all.json"
# output_pro_dir="./item_distribution/game_llama/0_2048_50_game_llama/probability_all.json"
# training_path="./data/game/train.csv"




CUDA_VISIBLE_DEVICES=$1 python gen_movie_logits.py \
        --base_model ${base_model} \
        --lora_weights ${lora_weights} \
        --item_path $item_path \
        --item_distribution ${item_distribution} \
        --start_idx $start_idx \
        --end_idx $end_idx \
        --output_itemid_dir ${output_itemid_dir} \
        --output_logits_dir ${output_logits_dir} \
        --output_pro_dir ${output_pro_dir} \
        --training_path ${training_path}









# item_path="./data/movie/movies.dat"
# for taDELETE_ME in $(seq 0 $taDELETE_MEs); do
#     if [ "$taDELETE_ME" -eq "$taDELETE_MEs" ]; then

#         end_idx=$total_lines
#     else
#         end_idx=$((start_idx + lines_per_taDELETE_ME - 1))
#     fi


#     if [ "$taDELETE_ME" -ge "$start_taDELETE_ME" ] && [ "$taDELETE_ME" -le "$end_taDELETE_ME" ]; then
#         echo "Running taDELETE_ME $taDELETE_ME with start_idx=$start_idx and end_idx=$end_idx"


#          CUDA_VISIBLE_DEVICES=$1 python gen_movie_logits.py \
#             --base_model $base_model \
#             --lora_weights ./model/$type/0_1024_$epoch_$sample \
#             --item_path $item_path \
#             --item_distribution ./data/movie/train.csv \
#             --start_idx $start_idx \
#             --end_idx $end_idx \
#             --output_itemid_dir ./item_distribution/0_1024_${epoch}_${sample}/item_id.json \
#             --output_logits_dir ./item_distribution/0_1024_${epoch}_${sample}/logits_${start_idx}_${end_idx}.json \
#             --output_pro_dir ./item_distribution/0_1024_${epoch}_${sample}/probability_${start_idx}_${end_idx}.json 
       
#     fi

#     # 更新开始行号
#     start_idx=$((end_idx + 1))
# done





: << !


item_path="./data/movie/movies.dat"
for taDELETE_ME in $(seq 0 $taDELETE_MEs); do
    if [ "$taDELETE_ME" -eq "$taDELETE_MEs" ]; then

        end_idx=$total_lines
    else
        end_idx=$((start_idx + lines_per_taDELETE_ME - 1))
    fi


    if [ "$taDELETE_ME" -ge "$start_taDELETE_ME" ] && [ "$taDELETE_ME" -le "$end_taDELETE_ME" ]; then
        echo "Running taDELETE_ME $taDELETE_ME with start_idx=$start_idx and end_idx=$end_idx"


         CUDA_VISIBLE_DEVICES=$1 python gen_movie_logits.py \
            --base_model $base_model \
            --lora_weights ./model/$type/0_1024_$epoch_$sample \
            --item_path $item_path \
            --item_distribution ./data/game/train.csv \
            --start_idx $start_idx \
            --end_idx $end_idx \
            --output_itemid_dir ./item_distribution/game_llama/0_1024_${epoch}_${sample}/item_id.json \
            --output_logits_dir ./item_distribution/game_llama/0_1024_${epoch}_${sample}/logits_${start_idx}_${end_idx}.json \
            --output_pro_dir ./item_distribution/game_llama/0_1024_${epoch}_${sample}/probability_${start_idx}_${end_idx}.json 
       
    fi

    # 更新开始行号
    start_idx=$((end_idx + 1))
done






!









: << !


# running single taDELETE_ME

start_taDELETE_ME=$2
end_taDELETE_ME=$2
taDELETE_MEs=16
type=multi
epoch=50
sample=10240
item_path="./data/movie/movies.dat"
total_lines=$(wc -l < "$item_path")
lines_per_taDELETE_ME=$((total_lines / taDELETE_MEs))
base_model='meta-llama/Llama-2-7b-DELETE_ME'
start_idx=0

echo "Total lines: $total_lines"
echo "Lines per part: $lines_per_taDELETE_ME"


for taDELETE_ME in $(seq 0 $taDELETE_MEs); do
    if [ "$taDELETE_ME" -eq "$taDELETE_MEs" ]; then

        end_idx=$total_lines
    else
        end_idx=$((start_idx + lines_per_taDELETE_ME - 1))
    fi


    if [ "$taDELETE_ME" -ge "$start_taDELETE_ME" ] && [ "$taDELETE_ME" -le "$end_taDELETE_ME" ]; then
        echo "Running taDELETE_ME $taDELETE_ME with start_idx=$start_idx and end_idx=$end_idx"


         CUDA_VISIBLE_DEVICES=$1 python gen_movie_logits.py \
            --base_model $base_model \
            --lora_weights ./model/$type/0_1024_$epoch_$sample \
            --item_path $item_path \
            --item_distribution ./data/movie/train.csv \
            --start_idx $start_idx \
            --end_idx $end_idx \
            --output_itemid_dir ./item_distribution/0_1024_${epoch}_${sample}/item_id.json \
            --output_logits_dir ./item_distribution/0_1024_${epoch}_${sample}/logits_${start_idx}_${end_idx}.json \
            --output_pro_dir ./item_distribution/0_1024_${epoch}_${sample}/probability_${start_idx}_${end_idx}.json 
       
    fi

    # 更新开始行号
    start_idx=$((end_idx + 1))
done


: << !

# merge and fill
item_path="./data/movie/movies.dat"
type=multi
epoch=50
CUDA_VISIBLE_DEVICES=$1 python gen_movie_logits.py \
        --base_model 'meta-llama/Llama-2-7b-DELETE_ME' \
        --lora_weights ./model/$type/0_1024_$epoch \
        --item_path $item_path \
        --item_distribution ./data/movie/train.csv \
        --start_idx $start_idx \
        --end_idx $end_idx \
        --output_itemid_dir ./item_distribution/0_1024_$epoch/item_id.json \
        --output_logits_dir ./item_distribution/0_1024_$epoch/logits_all.json \
        --output_pro_dir ./item_distribution/0_1024_$epoch/probability_all.json \
        --training_path './data/movie/train.csv'
!
!