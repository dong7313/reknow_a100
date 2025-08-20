import sys

import fire
import gradio as gr
import torch
torch.set_num_threads(1)
import transformers
import json
from transformers import  LogitsProcessorList, TemperatureLogitsWarper
from collections import defaultdict
import os
import torch.nn.functional as F
import difflib
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from peft import PeftModel
from transformers import GenerationConfig,  LlamaTokenizer
from transformers import LlamaForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from lp import *
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

try:
    if torch.backends.mps.is_available():
        device = "mps"
except:  # noqa: E722
    pass





class LLM:
    def __init__(self, base_model, lora_weights, num_beams= 4, 
                temperature=0.8, top_p = 0.9, top_k = 40, repetition_penalty=1.5, load_8bit = False, cal_scale=1.0):

        if 'llama' in base_model:
            self.tokenizer = LlamaTokenizer.from_pretrained(base_model)
            self.model = LlamaForCausalLM.from_pretrained(
                base_model,
                load_in_8bit=load_8bit,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            self.model = PeftModel.from_pretrained(
                self.model,
                lora_weights,
                torch_dtype=torch.float16,
                device_map={'': 0}
                )
            self.model.config.pad_token_id = self.tokenizer.pad_token_id = 0  # unk
            self.model.config.bos_token_id = 1
            self.model.config.eos_token_id = 2

        elif 'deepseek' in base_model:
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model,
                trust_remote_code=True,
                device_map='auto',
            )
            self.tokenizer = AutoTokenizer.from_pretrained(base_model)

            # self.tokenizer.pad_token_id = (
            #     0  # unk. we want this to be different from the eos token
            # )
            # self.model = PeftModel.from_pretrained(
            #     self.model,
            #     lora_weights,
            #     torch_dtype=torch.float16,
            #     device_map={'': 0}
            #     )
            self.model.config.pad_token_id = self.tokenizer.pad_token_id = 0  # unk
            self.model.config.bos_token_id = 1
            self.model.config.eos_token_id = 2

        elif 'Qwen' in base_model:
            # 加载模型
            self.model = transformers.AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float16,
                device_map='auto',
                trust_remote_code=True,
            )
            # if 'qwen_game' in lora_weights or 'qwen_movie' in lora_weights:
            #     self.model.resize_token_embeddings(151646)
            if 'qwen_game_5000_2048_1e3_8bit_50' in lora_weights:
                self.model.resize_token_embeddings(151646)
            elif 'qwen_movie_5000_2048_1e3_8bit_50' in lora_weights:
                self.model.resize_token_embeddings(151646)

            # 加载 LoRA 权重
            self.model = PeftModel.from_pretrained(
                self.model,
                lora_weights,
)
            if '1e' in lora_weights:
                self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                    lora_weights,  # 从 lora_weights 加载 tokenizer
                    padding_side="left",
                    use_fast=False,
                    trust_remote_code=True,
                )
                                # 检查并添加 pad_token
                if self.tokenizer.pad_token is None:
                    self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})  # 添加 pad_token
                    self.tokenizer.pad_token = '[PAD]'  # 设置 pad_token

            else:
                self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
                self.tokenizer.pad_token = self.tokenizer.eos_token


        #     #加载 base_model 的配置
        #     from safetensors.torch import load_file
        #     peft_model_state_dict = load_file(f"{lora_weights}/adapter_model.safetensors")
        # # 获取当前模型的权重形状
        #     current_embed_shape = self.model.base_model.model.model.embed_tokens.weight.shape
        #     current_lm_head_shape = self.model.base_model.model.lm_head.weight.shape
        #     # 调整 LoRA 权重的形状
        #     peft_model_state_dict['base_model.model.model.embed_tokens.weight'] = torch.cat([ peft_model_state_dict['base_model.model.model.embed_tokens.weight'],torch.zeros((current_embed_shape[0] - 151646, current_embed_shape[1]))], dim=0)


        #     peft_model_state_dict['base_model.model.lm_head.weight'] = torch.cat([
        #         peft_model_state_dict['base_model.model.lm_head.weight'],
        #         torch.zeros((current_lm_head_shape[0] - 151646, current_lm_head_shape[1]))   ], dim=0)
        #     self.model.load_state_dict(peft_model_state_dict, strict=False)

            # self.model = PeftModel.from_adapter(lora_weights + 'adapter_model.safetensors',
                                    # model=self.model, 
                                    # config=lora_weights + 'adapter_config.json')
        #     self.model.load_adapter(lora_weights )
        self.tokenizer.padding_side = "left"


        if not load_8bit:
            self.model.half()  # seems to fix bugs for some users.

        self.model.eval()
        if torch.__version__ >= "2" and sys.platform != "win32":
            self.model = torch.compile(self.model)

     

        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.num_beams = num_beams
        self.repetition_penalty = repetition_penalty
        self.max_new_tokens = 128
        self.prompt_end_len = -4
        self.cal_scale = float(cal_scale)

    def build_hash_dict(self, base_model, info_file):
        with open(info_file, 'r') as f:
            info = f.readlines()
            # info = ["\"" + _.split('::')[1] + "\"" for _ in info]
            info = [ _.split('::')[1] + "\"" for _ in info]
    #         info = [f'''### Response: 
    # {_}''' for _ in info]   # todo:不太清楚这里，但是看起来什么都不影响
        

        # if base_model.lower().find("llama") > -1:
        #     prefixID = [self.tokenizer(_).input_ids[1:] for _ in info]
        # else:
        #     prefixID = [self.tokenizer(_).input_ids for _ in info]
        prefixID = [[376] + self.tokenizer(_).input_ids[1:] for _ in info] # keep bos token
        hash_dict = defaultdict(set)
        sasrec_dict = defaultdict(set)
        for index, ID in enumerate(prefixID):
            ID.append(self.tokenizer.eos_token_id)
            for i in range(len(ID)):
                hash_number = get_hash(ID[:i])
                hash_dict[hash_number].add(ID[i])
                sasrec_dict[hash_number].add(index)
        for key in hash_dict.keys():
            hash_dict[key] = list(hash_dict[key])
        for key in sasrec_dict.keys():
            sasrec_dict[key] = list(sasrec_dict[key])
        self.hash_dict = hash_dict
        return hash_dict
            
    def generate_prompt(self, instruction, input=None, inst_type = 'base',):
        if inst_type == 'base':
            if input:
                return f"""Below is an instruction that describes a taDELETE_ME, paired with an input that provides further context. Write a response that appropriately completes the request.  

        ### Instruction:
        {instruction}

        ### Input:
        {input}

        ### Response:
        """
            else:
                return f"""Below is an instruction that describes a taDELETE_ME. Write a response that appropriately completes the request.  

        ### Instruction:
        {instruction}

        ### Response:
        """
        elif inst_type == 'diversity':
            return f"""Below is an instruction that describes a taDELETE_ME, paired with an input that provides further context. Write a response that appropriately completes the request.  

        ### Instruction:
        {instruction} Focus on fair recommendations, balancing popular and lesser-known movies.

        ### Input:
        {input}

        ### Response:
        """

    def evaluate(self,
        instructions,
        inst_type='base',
        inputs=None,
        length_penalty=1.0,
        **kwargs,
    ):
        prompt = [self.generate_prompt(instruction, input, inst_type) for instruction, input in zip(instructions, inputs)]
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True).to(device)
        # print(type(self.temperature), self.temperature)
        generation_config = GenerationConfig(
            # top_p=self.top_p,
            # top_k=self.top_k,
            num_beams=self.num_beams,
            num_return_sequences=self.num_beams,
            # temperature = self.temperature,
            # top_k=self.top_k,
            # repetition_penalty=self.repetition_penalty,
            **kwargs,
        )

        with torch.no_grad():
            generation_output = self.model.generate(
                **inputs,
                generation_config=generation_config,
                return_dict_in_generate=True,
                # output_scores=True,
                max_new_tokens=self.max_new_tokens,
            )
        s = generation_output.sequences
        output = self.tokenizer.batch_decode(s, DELETE_MEip_special_tokens=True)
        output = [_.split('Response:\n')[-1] for _ in output]
        real_outputs = [output[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        len_input = len(inputs.input_ids[0])
        
        output_ids = [
    [s[i][len_input:].tolist() for i in range(j * self.num_beams, (j + 1) * self.num_beams)]
    for j in range(len(output) // self.num_beams)
]
        return real_outputs, output_ids


    def evaluate_seq_constrain(self,
        instructions,
        inputs,
        working_dir,
        inst_type='base',
        **kwargs,

    ):
        print(inputs)
        prompt = [self.generate_prompt(instruction, input, inst_type) for instruction, input in zip(instructions, inputs)]
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True).to(device)
        generation_config = GenerationConfig(
            # top_p=self.top_p,
            # top_k=self.top_k,
            num_beams=self.num_beams,
            num_return_sequences=self.num_beams,
            # temperature = self.temperature,
            # top_k=self.top_k,
            # repetition_penalty=self.repetition_penalty,
            **kwargs,
        )

        with open(os.path.join(working_dir, './token_adj_p.json'), 'r') as json_file:
            cal_scores_dict = json.load(json_file)

        prefix = TokenCalLogitsProcessor(
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                num_beams=self.num_beams,
                cal_scores=cal_scores_dict,
                cal_scale=0.0,
                prompt_lens=len(inputs.input_ids[0]),
                tokenizer = self.tokenizer,
                Upper = 75,
                Lower = 20,

            )

        # logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=self.temperature), prefix])
        logits_processor = LogitsProcessorList([prefix])
        with torch.no_grad():
          
            generation_output = self.model.generate(
                **inputs,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=self.max_new_tokens,
                logits_processor=logits_processor,
            )
        seqs = generation_output.sequences
        output = self.tokenizer.batch_decode(seqs, DELETE_MEip_special_tokens=True)
        output = [_.split('Response:\n')[-1] for _ in output]
        real_outputs = [output[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        
        
        output_scores = generation_output.scores # output scores  [output_len * batch*beams * token]
        seq_scores = generation_output['sequences_scores'].tolist()
        # transofre generation utils
        ps = [F.softmax(output,dim=-1) for output in output_scores]
        output_ids = []
        output_logits = []
        output_ps = []

        len_input = len(inputs.input_ids[0])
        for seq_idx, s in enumerate(seqs):
            output_s = []
            logits = []
            probs = []
            for j, token in enumerate(s[len_input:]):
                logits.append(output_scores[j][seq_idx][token].item())  # 第j步，第i个序列的logit
                probs.append(np.float64(F.softmax(output_scores[j][seq_idx], dim=-1)[token].item()))
                # probs.append(ps[j][seq_idx][token].item())
                output_s.append(token.item())
                if token.item() == self.tokenizer.eos_token_id:
                    break
            output_ids.append(output_s)
            output_logits.append(logits)
            output_ps.append(probs)
        real_ids = [output_ids[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        real_logits = [output_logits[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        real_ps = [output_ps[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        real_scores = [seq_scores[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        print(real_outputs)
        print(real_scores)
        print(real_ids)
        return real_outputs, real_ids, real_logits, real_ps, real_scores

    def evaluate_d3(self,
        instructions,
        inputs,
        working_dir,
        inst_type='base',
        **kwargs,

    ):
        print(inputs)
        prompt = [self.generate_prompt(instruction, input, inst_type) for instruction, input in zip(instructions, inputs)]
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True).to(device)
        generation_config = GenerationConfig(
            # top_p=self.top_p,
            # top_k=self.top_k,
            num_beams=self.num_beams,
            num_return_sequences=self.num_beams,
            # temperature = self.temperature,
            # top_k=self.top_k,
            # repetition_penalty=self.repetition_penalty,
            **kwargs,
        )

        # with open(os.path.join(working_dir, './sas_token_adj_p.json'), 'r') as json_file:
        with open(os.path.join(working_dir, './token_adj_p.json'), 'r') as json_file:
            # cal_scores_dict = json.load(json_file)
            cal_scores_dict = json.load(json_file)

        prefix = D3Processor(
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                num_beams=self.num_beams,
                cal_scores=cal_scores_dict,
                cal_scale=0.0,
                prompt_lens=len(inputs.input_ids[0]),
                tokenizer = self.tokenizer,
                Upper = 75,
                Lower = 20,

            )

        # logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=self.temperature), prefix])
        logits_processor = LogitsProcessorList([prefix])
        with torch.no_grad():
          
            generation_output = self.model.generate(
                **inputs,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=self.max_new_tokens,
                logits_processor=logits_processor,
            )
        s = generation_output.sequences
        output = self.tokenizer.batch_decode(s, DELETE_MEip_special_tokens=True)
        output = [_.split('Response:\n')[-1] for _ in output]
        real_outputs = [output[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        len_input = len(inputs.input_ids[0])
        
        output_ids = [
    [s[i][len_input:].tolist() for i in range(j * self.num_beams, (j + 1) * self.num_beams)]
    for j in range(len(output) // self.num_beams)
]
        return real_outputs, output_ids


    def evaluate_seq(self,
        instructions,
        inst_type='base',
        inputs=None,
        **kwargs,
    ):
        prompt = [self.generate_prompt(instruction, input, inst_type) for instruction, input in zip(instructions, inputs)]
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True).to(device)
        stop_token = self.tokenizer.encode("\n", add_special_tokens=False)[1]

        generation_config = GenerationConfig(
            # top_p=self.top_p,
            # top_k=self.top_k,
            num_beams=self.num_beams,
            num_return_sequences=self.num_beams,
            # temperature = self.temperature,
            # top_k=self.top_k,
            # repetition_penalty=self.repetition_penalty,

            **kwargs,
        )

        with torch.no_grad():
            generation_output = self.model.generate(
                **inputs,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=self.max_new_tokens,
                # eos_token_id=stop_token,
            )
        print('done')
        seqs = generation_output.sequences
        output = self.tokenizer.batch_decode(seqs, DELETE_MEip_special_tokens=True)
        output = [_.split('Response:\n')[-1] for _ in output]
        real_outputs = [output[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        
        # def get_closest_match_movie()
        # closest_match = difflib.get_close_matches(first_rec, movies_ids_list, n=1)
        #     if closest_match != []:
        #         score = difflib.SequenceMatcher(None, first_rec, closest_match[0]).ratio()
        #         if score >= 0.7:
        #             item_id = movies_ids_list.index(closest_match[0])
        #             pre_rec.append((user, item_id, 1))
        #         else:
        #             pre_rec.append((user, random.randint(120000,12000000), 1))
        #             hallucination.append((user, first_rec, 1))


        # return real_output, real_ids, real_logits, real_ps     可能里面是有其他的东西的，我可以从376和最后一个字符给他抓出来嘻嘻
        
        
        output_scores = generation_output.scores # output scores  [output_len * batch*beams * token]
        ps = [F.softmax(output,dim=-1) for output in output_scores]
        output_ids = []
        output_logits = []
        output_ps = []

        len_input = len(inputs.input_ids[0])
        for seq_idx, s in enumerate(seqs):
            output_s = []
            logits = []
            probs = []
            for j, token in enumerate(s[len_input:]):
                logits.append(output_scores[j][seq_idx][token].item())  # 第j步，第i个序列的logit
                probs.append(F.softmax(output_scores[j][seq_idx], dim=-1)[token].item())
                # probs.append(ps[j][seq_idx][token].item())
                output_s.append(token.item())
                
                if token.item() == self.tokenizer.eos_token_id:
                    break
            output_ids.append(output_s)
            output_logits.append(logits)
            output_ps.append(probs)
        real_ids = [output_ids[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        real_logits = [output_logits[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        real_ps = [output_ps[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]

        return real_outputs, real_ids, real_logits, real_ps



    def evaluate_constrain(self,
            instructions,
            inputs,
            **kwargs,
        ):
        print('start constrain')
        prompt = [self.generate_prompt(instruction, input) for instruction, input in zip(instructions, inputs)]
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True).to(device)
        generation_config = GenerationConfig(
            num_beams=self.num_beams,

            # top_p=0,
            # top_k=10,
            num_return_sequences=self.num_beams,
            pad_token_id = self.model.config.pad_token_id,
            eos_token_id = self.model.config.eos_token_id,
            max_new_tokens = self.max_new_tokens,
            **kwargs
        )
        prefix = PrefixConstrainedLogitsProcessor(
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                num_beams=self.num_beams,
                
                hash_dict=self.hash_dict,
                prompt_len=inputs.input_ids[0].shape[0]
            )
        logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=self.temperature), prefix])
        logits_processor = LogitsProcessorList([prefix])
        with torch.no_grad():
            generation_output = self.model.generxiaate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                # num_beams=self.num_beams,
                generation_config=generation_config,
                return_dict_in_generate=True,
                # logits_processor = prefix,
                logits_processor=logits_processor,
                eos_token_id=self.model.config.eos_token_id, # todo:定义停止字符
                pad_token_id=self.model.config.pad_token_id,
            )

        s = generation_output.sequences
        output = self.tokenizer.batch_decode(s, DELETE_MEip_special_tokens=True)
        output = [_.split('Response:\n')[-1] for _ in output]
        real_outputs = [output[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        return real_outputs



    def evaluate_token(self,
            instructions,
            inputs,
            working_dir,
            Lower, Upper,
            length_penalty=1.0,
            **kwargs,
        ):

        prompt = [self.generate_prompt(instruction, input) for instruction, input in zip(instructions, inputs)]
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True).to(device)
        generation_config = GenerationConfig(
            num_beams=self.num_beams,
            num_return_sequences=self.num_beams,
            pad_token_id = self.model.config.pad_token_id,
            eos_token_id = self.model.config.eos_token_id,
            max_new_tokens = self.max_new_tokens,
            **kwargs
        )


        with open(os.path.join(working_dir, './token_adj_p.json'), 'r') as json_file:
            cal_scores_dict = json.load(json_file)

        # with open(os.path.join(working_dir, './token_adj_p_train.json'), 'r') as json_file:
        #     cal_scores_dict = json.load(json_file)
        prefix = TokenCalLogitsProcessor(
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                num_beams=self.num_beams,
                cal_scores=cal_scores_dict,
                cal_scale=self.cal_scale,
                prompt_lens=len(inputs.input_ids[0]),
                                tokenizer = self.tokenizer,
                Upper = Upper,
                Lower = Lower,

            )
        item_file = './item_distribution/0_1024_50/item_id.json'
        
        my_token = set()
        with open(item_file, 'r') as f:
            results = json.load(f)
        logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=self.temperature), prefix])
        logits_processor = LogitsProcessorList([prefix])
        with torch.no_grad():
            generation_output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                # num_beams=self.num_beams,
                generation_config=generation_config,
                length_penalty=length_penalty,
                return_dict_in_generate=True,
                # logits_processor = prefix,
                # output_scores=True,
                logits_processor=logits_processor,
                eos_token_id=self.model.config.eos_token_id, # todo:定义停止字符
                pad_token_id=self.model.config.pad_token_id,
            )

        s = generation_output.sequences
        # outputs['sequences_scores']
        # transofre generation utils
        # output_scores = generation_output.scores max_output_len * num_beams_ * token_len
        # print(torch.stack([s[i, len(inputs.input_ids[0]):] for i in range(4)]))
        output = self.tokenizer.batch_decode(s, DELETE_MEip_special_tokens=True)
        output = [_.split('Response:\n')[-1] for _ in output]
        real_outputs = [output[i * self.num_beams: (i + 1) * self.num_beams] for i in range(len(output) // self.num_beams)]
        # print(real_outputs)
        len_input = len(inputs.input_ids[0])
        output_ids = [
    [s[i][len_input:].tolist() for i in range(j * self.num_beams, (j + 1) * self.num_beams)]
    for j in range(len(output) // self.num_beams)
]
        
        return real_outputs, output_ids

