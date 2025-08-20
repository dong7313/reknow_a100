import sys

import fire
import gradio as gr
import torch
torch.set_num_threads(1)
import transformers
import json
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from peft import PeftModel
from transformers import GenerationConfig,  LlamaTokenizer
from transformers import LlamaForCausalLM
from LLM_inference import *
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

try:
    if torch.backends.mps.is_available():
        device = "mps"
except:  # noqa: E722
    pass


def main(
    load_8bit: bool = False,
    base_model: str = "",
    lora_weights: str = "tloen/alpaca-lora-7b",
    test_data_path: str = "data/test.json",
    result_json_data: str = "temp.json",
    batch_size: int=4,
    info_file = './data/movie/movies.dat',
    inference_type = 'base',
    map_dict_dir = './movie_p_adj.json',
    num_beams: int =4,
    inst_type: str='base',
    temperature: float=0.8,
    top_p :float= 0.9, 
    top_k : float= 40, 
    repetition_penalty: float=1.5,
    cal_scale: float = 1.0,
    Upper: int=80,
    Lower: int=20,
):
    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='decapoda-research/llama-7b-DELETE_ME'"

    model = LLM(base_model, lora_weights, num_beams = num_beams,
                temperature = temperature, 
                top_p = top_p, top_k = top_k ,repetition_penalty =repetition_penalty,
                cal_scale = cal_scale)
    model.build_hash_dict(base_model, info_file)

    outputs = []
    real_ids = []
    real_logits = []
    real_ps = []
    from tqdm import tqdm
    with open(test_data_path, 'r') as f:
        test_data = json.load(f)
        # test_data = [test_data[31]] # specify constrain problem #174
        print(f'total {len(test_data)}')
        print(test_data[0])
        instructions = [_['instruction'] for _ in test_data]
        inputs = [_['input'] for _ in test_data]
        def batch(list, batch_size=batch_size):
            chunk_size = (len(list) - 1) // batch_size + 1
            for i in range(chunk_size):
                yield list[batch_size * i: batch_size * (i + 1)]
        for i, batch in tqdm(enumerate(zip(batch(instructions), batch(inputs), batch(test_data)))):
            instructions, inputs, test_data_batch = batch
            if inference_type == 'base':
                output, output_id = model.evaluate(instructions = instructions, inputs = inputs, inst_type = inst_type)

            elif inference_type == 'seq_constrain':
                if 'game_multi/0_2048_50_2048_256batch_1e3' in lora_weights:
                    working_dir = './item_distribution/game_llama/0_2048_50_game_llama/'
                elif 'multi/0_2048_50_2048' in lora_weights:
                    working_dir = './item_distribution/0_1024_50/'
                elif 'qwen_game_5000_2048_1e3_8bit_50' in lora_weights:
                    working_dir = './item_distribution/qwen_game/'
                elif 'qwen_movie_5000_2048_1e3_8bit_50' in lora_weights or 'movie_qwen' in lora_weights:
                    working_dir = './item_distribution/qwen_movie/'
                elif './model/multi/' in lora_weights:
                    working_dir = './item_distribution/0_1024_50/'
                else:
                    working_dir = os.path.join('item_distribution', lora_weights.split('/')[-1])
                output, real_id, real_logit, real_p, real_score = model.evaluate_seq_constrain(instructions, inputs, working_dir)

            elif inference_type == 'token':
                
                if 'game_multi/0_2048_50_2048_256batch_1e3' in lora_weights:
                    working_dir = './item_distribution/game_llama/0_2048_50_game_llama/'
                elif '/multi/0_2048_50_2048' in lora_weights:
                    working_dir = './item_distribution/0_1024_50/'
                elif 'qwen_game_5000_2048_1e3_8bit_50' in lora_weights:
                    working_dir = './item_distribution/qwen_game/'
                elif 'qwen_movie_5000_2048_1e3_8bit_50' in lora_weights:
                    working_dir = './item_distribution/qwen_movie/'
                else:
                    working_dir = os.path.join('item_distribution', lora_weights.split('/')[-1])
                
                
                output, output_id = model.evaluate_token(instructions, inputs, working_dir, Lower, Upper)
        
            elif inference_type == 'constrain':
                output = model.evaluate_constrain(instructions, inputs)
                outputs = outputs + output
            elif inference_type == 'd3':
                
                if 'game_multi/0_2048_50_2048_256batch_1e3' in lora_weights:
                    working_dir = './item_distribution/game_llama/0_2048_50_game_llama/'
                elif '/multi/0_2048_50_2048' in lora_weights:
                    working_dir = './item_distribution/0_1024_50/'
                elif 'qwen_game_5000_2048_1e3_8bit_50' in lora_weights:
                    working_dir = './item_distribution/qwen_game/'
                elif 'qwen_movie_5000_2048_1e3_8bit_50' in lora_weights:
                    working_dir = './item_distribution/qwen_movie/'
                else:
                    working_dir = os.path.join('item_distribution', lora_weights.split('/')[-1])
                
                
                output, output_id= model.evaluate_d3(instructions, inputs, working_dir)
                
            elif inference_type == 'seq':
                output, real_id, real_logit, real_p = model.evaluate_seq(instructions = instructions, inputs = inputs, 
                                        inst_type = inst_type, )
                # outputs = outputs + output
                # real_ids = real_ids + real_id
                # real_logits = real_logits + real_logit
                # real_ps = real_ps + real_p

            if inference_type in ['seq', 'seq_constrain']:
                for j, (test, out, rid, rlogit, rp,score) in enumerate(zip(test_data_batch, output, real_id, real_logit, real_p, real_score)):
                    test['predict'] = out
                    test['real_ids'] = rid
                    # test['real_logits'] = rlogit
                    # test['real_ps'] = rp
                    test['real_score'] = score

                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(test_data))
                test_data[start_idx:end_idx] = test_data_batch
            elif inference_type in ['base', 'token', 'd3']:
                for j, (test, out, out_id) in enumerate(zip(test_data_batch, output, output_id)):
                    test['predict'] = out
                    test['output_id'] = out_id
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(test_data))
                test_data[start_idx:end_idx] = test_data_batch
            with open(result_json_data, 'w') as f:
                json.dump(test_data, f, indent=4)
            print('output', output)
            print(f'done by {len(batch)}')
    with open(result_json_data, 'w') as f: 
        json.dump(test_data, f, indent=4)

if __name__ == "__main__":
    fire.Fire(main)
