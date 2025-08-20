#  Taking movie as an example
epoch=50
inference_type=seq
inst_type=base
# inst_type=diversity
temperature=0.8
num_beams=4
top_k=50      
repetition_penalty=1.2 
cuda_device=$1
cal_scale=1.0
sample=2048

type=multi
base_model='meta-llama/Llama-2-7b-DELETE_ME' # Qwen/Qwen-7B

# type=qwen
# base_model='meta-llama/Llama-2-7b-DELETE_ME' # Qwen/Qwen-7B

# type=deepseek
# base_model='deepseek-ai/DeepSeek-R1-Distill-Qwen-7B' # Qwen/Qwen-7B

Upper=80
Lower=20
for i in "$@"
do
    case $i in
        temperature=*)
            temperature="${i#*=}"
            shift
            ;;
        num_beams=*)
            num_beams="${i#*=}"
            shift
            ;;
        inst_type=*)
            inst_type="${i#*=}"
            shift
            ;;
        inference_type=*)
            inference_type="${i#*=}"
            shift
            ;;
        top_k=*)
            top_k="${i#*=}"
            shift
            ;;
        repetition_penalty=*)
            repetition_penalty="${i#*=}"
            shift
            ;;
        cal_scale=*)
            cal_scale="${i#*=}"
            shift
            ;;
        sample=*)
            sample="${i#*=}"
            shift
            ;;
        epoch=*)
            epoch="${i#*=}"
            shift
            ;;
        Lower=*)
            Lower="${i#*=}"
            shift
            ;;
        Upper=*)
            Upper="${i#*=}"
            shift
            ;;
        base_model=*)
            base_model="${i#*=}"
            shift
            ;;
        *)
            ;;
    esac
done



if [ "$base_model" = 'meta-llama/Llama-2-7b-DELETE_ME' ]; then
    type=multi
else
    type=qwen
fi 

echo $type, $base_model,$lora_weights

if [ "$sample" -eq 1024 ] && ["$base_model" = 'meta-llama/Llama-2-7b-DELETE_ME' ]; then
    lora_weights=./model/$type/0_1024_$epoch
    result_json_data=./movie_result/$type/movie_${epoch}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_val.json
else
    lora_weights=./model/$type/0_${sample}_${epoch}_${sample}
    result_json_data=./movie_result/$type/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_${temperature}_lpinf.json
fi

# lora_weights=./model/$type/0_${sample}_${epoch}_${sample}_test

# result_json_data=./movie_result/$type/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}.json


# # lora_weights=./model/multi/0_102400_51_102400/checkpoint-24800
# echo $result_json_data
# # deepseek movie
# lora_weights=./model/movie_deepseek/0_2048_50_2048_wd
# type=deepseek
# # base_model='deepseek-ai/DeepSeek-R1-Distill-Qwen-7B' # Qwen/Qwen-7B
# base_model='deepseek-ai/DeepSeek-R1-Distill-Qwen-14B'
# result_json_data=./movie_result/${type}_movie/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_val.json
# # 
# # qwen
# base_model="Qwen/Qwen2-7B"
# type=qwen
# lora_weights="/home/data2/xiaoyu/exp_test/BIGRec/Axolo/axolotl/outputs/qwen_movie_5000_2048_1e3_8bit_50/"
# result_json_data=./movie_result/${type}_movie/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_${temperature}_lpinf.json


# test1
# lora_weights="./model/multi/0_7440_30_7440"
# base_model='meta-llama/Llama-2-7b-DELETE_ME' # Qwen/Qwen-7B
# result_json_data="./movie_result/$type/movie_${epoch}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_test7440.json"

# # # test2
# lora_weights="./model/multi/0_2048_30_2048"
# base_model='meta-llama/Llama-2-7b-DELETE_ME' # Qwen/Qwen-7B
# result_json_data="./movie_result/$type/movie_${epoch}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_test2048.json"

# # test3
# lora_weights="./model/multi/0_4096_30_4096"
# base_model='meta-llama/Llama-2-7b-DELETE_ME' # Qwen/Qwen-7B
# result_json_data="./movie_result/$type/movie_${epoch}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_test4096.json"

# # rw
# lora_weights="./model/multi/0_2048_30_2048_rw"
# base_model='meta-llama/Llama-2-7b-DELETE_ME' # Qwen/Qwen-7B
# result_json_data="./movie_result/$type/movie_${epoch}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_rw.json"



# # test1 qwen
# lora_weights="/home/data2/xiaoyu/exp_test/BIGRec/Axolo/axolotl/outputs/qwen_movie_5000_2048_1e3_8bit_30"
# base_model="Qwen/Qwen2-7B"
# type=qwen
# result_json_data=./movie_result/${type}_movie/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_${temperature}_rw.json


# # test2 qwen

# lora_weights="/home/data2/xiaoyu/exp_test/BIGRec/Axolo/axolotl/outputs/qwen_movie_5000_4096_1e3_8bit_30"
# base_model="Qwen/Qwen2-7B"
# type=qwen
# result_json_data=./movie_result/${type}_movie/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_${temperature}_4096.json

# # qwen ./model/movie_qwen//0_2048_50_2048_rw
# lora_weights="./model/movie_qwen//0_2048_50_2048_rw"
# base_model='Qwen/Qwen2-7B' # Qwen/Qwen-7B
# type=qwen
# result_json_data="./movie_result/qwen_movie//movie_${epoch}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_rw.json"


# # # llama  d3 ./model/movie_qwen//0_2048_50_2048_rw
# lora_weights="./model/multi/0_2048_50_2048"
# base_model='meta-llama/Llama-2-7b-DELETE_ME' # Qwen/Qwen-7B
# result_json_data="./movie_result/multi//movie_${epoch}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_d3.json"


# # # # #qwen  d3 ./model/movie_qwen//0_2048_50_2048_rw
# # # lora_weights="/home/data2/xiaoyu/exp_test/BIGRec/Axolo/axolotl/outputs/qwen_movie_5000_2048_1e3_8bit_50/"
# # # type='qwen'
# # # base_model='Qwen/Qwen2-7B' # Qwen/Qwen-7B
# # # # result_json_data="./movie_result/multi//movie_${epoch}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_d3.json"
# # # result_json_data=./movie_result/${type}_movie/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_${temperature}_d3.json



# # for movielens
# echo $type, $base_model,$lora_weights,$result_json_data
# CUDA_VISIBLE_DEVICES=$cuda_device python inference.py \
#     --base_model ${base_model} \
#     --lora_weights $lora_weights \
#     --test_data_path ./data/movie/test_5000.json \
#     --result_json_data $result_json_data \
#     --inference_type ${inference_type} \
#     --num_beams $num_beams \
#     --inst_type ${inst_type} \
#     --temperature ${temperature} \
#     --top_k ${top_k} \
#     --repetition_penalty $repetition_penalty \
#     --cal_scale $cal_scale \
#     --Lower ${Lower} \
#     --Upper ${Upper}

    # --test_data_path ./data/movie/test_5000.json \
    # --result_json_data ./movie_result/$type/movie_${epoch}_${inference_type}_${inst_type}_${num_beams}.json \


# for game
# result_json_data=./movie_result/${type}_game/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_inf.json
# lora_weights=./model/game_${type}/0_${sample}_${epoch}_${sample}
# lora_weights=./model/game_multi/0_2048_50_2048_256batch_1e3
#  # for llama game



# # # deepseek game
# # lora_weights=./model/game_deepseek/0_2048_50_2048
# # type=deepseek
# # base_model='deepseek-ai/DeepSeek-R1-Distill-Qwen-7B' # Qwen/Qwen-7B
# # result_json_data=./movie_result/${type}_game/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_val.json

# #qwen
# base_model="Qwen/Qwen2-7B"
# type=qwen
# lora_weights="/home/data2/xiaoyu/exp_test/BIGRec/Axolo/axolotl/outputs/qwen_game_5000_2048_1e3_8bit_50/"
# result_json_data=./movie_result/${type}_game/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_inf.json


# # llama d3
# result_json_data=./movie_result/${type}_game/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_d3.json
# # lora_weights=./model/game_${type}/0_${sample}_${epoch}_${sample}
# lora_weights=./model/game_multi/0_2048_50_2048_256batch_1e3


# qwen d3
type=qwen
base_model="Qwen/Qwen2-7B"
result_json_data=./movie_result/${type}_game/movie_${epoch}_${sample}_${inference_type}_${inst_type}_${num_beams}_${cal_scale}_${Lower}_${Upper}_d3.json
# lora_weights=./model/game_multi/0_2048_50_2048_256batch_1e3
lora_weights="/home/data2/xiaoyu/exp_test/BIGRec/Axolo/axolotl/outputs/qwen_game_5000_2048_1e3_8bit_50/"


echo $lora_weights, $base_model, $result_json_data
CUDA_VISIBLE_DEVICES=$cuda_device python inference.py \
    --base_model ${base_model} \
    --lora_weights $lora_weights \
    --test_data_path ./data/game/test_5000.json \
    --result_json_data $result_json_data \
    --inference_type ${inference_type} \
    --num_beams $num_beams \
    --inst_type ${inst_type} \
    --temperature ${temperature} \
    --top_k ${top_k} \
    --repetition_penalty $repetition_penalty \
    --cal_scale $cal_scale \
    --Lower ${Lower} \
    --Upper ${Upper}

    # --test_data_path ./data/movie/test_5000.json \
    # --result_json_data ./movie_result/$type/movie_${epoch}_${inference_type}_${inst_type}_${num_beams}.json \
