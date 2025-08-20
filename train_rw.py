import os
os.environ['LD_LIBRARY_PATH'] = 'YOUR_CONDA_ENV/lib'
import sys
from typing import List
import warnings
import numpy as np 
import fire
import torch
import json
import re
import transformers
from tqdm import tqdm
from datasets import load_dataset, concatenate_datasets
from transformers import EarlyStoppingCallback
# from transformers import AutoModel, AutoTokenizer
"""
Unused imports:`
import torch.nn as nn
import bitsandbytes as bnb
"""

from peft import (  # noqa: E402
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    # prepare_model_for_int8_training,
    # prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from transformers import LlamaForCausalLM, LlamaTokenizer  # noqa: F402

def read_json(json_file:str) -> dict:
    f = open(json_file, 'r')
    return json.load(f)

def gh_tr(category:str,test_data,name2genre:dict,genre_dict:dict):
    print(type(test_data))
    for data in tqdm(test_data,desc="Processing category data......"):
        input = data['input']
        names = re.findall(r'"([^"]+)"', input)
        for name in names:
            if name in name2genre:
                genres = name2genre[name]
            else:
                continue
            for genre in genres:
                if genre in genre_dict:
                    genre_dict[genre] += 1/len(genres)
    gh = [genre_dict[x] for x in genre_dict]
    gh_normalize = [x/sum(gh) for x in gh]
    return gh_normalize

def gh_ta(category:str,test_data,name2genre:dict,genre_dict:dict):
    for data in tqdm(test_data,desc="Processing category data......"):
        input = data['output']
        names = re.findall(r'"([^"]+)"', input)
        for name in names:
            if name in name2genre:
                genres = name2genre[name]
            else:
                # print(f"Not exist in name2genre:{name}")
                continue
            for genre in genres:
                if genre in genre_dict:
                    genre_dict[genre] += 1/len(genres)
    gh = [genre_dict[x] for x in genre_dict]
    gh_normalize = [x/sum(gh) for x in gh]
    return gh_normalize

def weight_dict(category:str,test_data,name2genre:dict,genre_dict:dict):
    GH_tr = gh_tr(category,test_data,name2genre,genre_dict)
    GH_ta = gh_ta(category,test_data,name2genre,genre_dict)
    weight_dict = {}
    idx = 0
    for category in genre_dict:
        
        weight_dict[category] = GH_tr[idx] / GH_ta[idx] if GH_ta[idx] else 0
        idx += 1

    return weight_dict

def cal_weight(category:str,test_data,name2genre:dict,genre_dict:dict):
    weights = []
    w_dict = weight_dict(category,test_data,name2genre,genre_dict)
    print(f"Length of data:{len(test_data)}")
    for data in tqdm(test_data,desc="Processing category data......"):
        weight = []
        target_item = data['output'].strip("\n").strip("\"")
        if target_item in name2genre :
            genres = name2genre[target_item]
            for genre in genres:
                if genre in genre_dict:
                    weight.append(w_dict[genre])
            if len(weight)>0:
                weight = sum(weight) / len(weight)
                weights.append(weight)
            else:
                weights.append(1)
        else:
            weights.append(1)
    print(f"Length of weights:{len(weights)}")
    return weights

def train(
    # model/data params
    # output_dir="./model/multi/0_2048_30_2048_rw",
    
    
    # train_data_path: List[str] = ["./data/movie/train.json"],
    # val_data_path: List[str] = ["./data/movie/valid_5000.json"],
    base_model ="meta-llama/Llama-2-7b-DELETE_ME",
    output_dir="./model/game_multi//0_2048_30_2048_rw",
    train_data_path: List[str] = ["./data/game/train.json"],
    val_data_path: List[str] = ["./data/game/valid_5000.json"],
    sample: int = 2048,
    category:str='movie',
    seed: int = 0,
    # training hyperparams
    batch_size: int = 128,
    micro_batch_size: int = 4,
    num_epochs: int = 10,
    learning_rate: float = 3e-4,
    cutoff_len: int = 512,
    # lora hyperparams
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    weight_decay:float = 1e-3,
    lora_target_modules: List[str] = [
        "q_proj",
        "v_proj",
    ],
    # llm hyperparams
    train_on_inputs: bool = True,  # if False, maDELETE_MEs out inputs in loss
    group_by_length: bool = False,  # faster, but produces an odd training loss curve
    # wandb params
    wandb_project: str = "",
    wandb_run_name: str = "",
    wandb_watch: str = "",  # options: false | gradients | all
    wandb_log_model: str = "",  # options: false | true
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter

):
    print(
        f"Training Alpaca-LoRA model with params:\n"
        f"base_model: {base_model}\n"
        f"train_data_path: {train_data_path}\n"
        f"val_data_path: {val_data_path}\n"
        f"sample: {sample}\n"
        f"seed: {seed}\n"
        f"output_dir: {output_dir}\n"
        f"batch_size: {batch_size}\n"
        f"micro_batch_size: {micro_batch_size}\n"
        f"num_epochs: {num_epochs}\n"
        f"learning_rate: {learning_rate}\n"
        f"cutoff_len: {cutoff_len}\n"
        f"lora_r: {lora_r}\n"
        f"lora_alpha: {lora_alpha}\n"
        f"lora_dropout: {lora_dropout}\n"
        f"lora_target_modules: {lora_target_modules}\n"
        f"train_on_inputs: {train_on_inputs}\n"
        f"group_by_length: {group_by_length}\n"
        f"wandb_project: {wandb_project}\n"
        f"wandb_run_name: {wandb_run_name}\n"
        f"wandb_watch: {wandb_watch}\n"
        f"wandb_log_model: {wandb_log_model}\n"
        f"resume_from_checkpoint: {resume_from_checkpoint}\n"
    )
    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='decapoda-research/llama-7b-DELETE_ME'"
    gradient_accumulation_steps = batch_size // micro_batch_size
    # print(f"gradient_accumulation_steps: {gradient_accumulation_steps}")



    def get_genre_dict():
        f = open('./data/movie/movies.dat', 'r', encoding='ISO-8859-1')
        movies = f.readlines()
        genre_dict = {}
        for _ in movies:
            for genre in _.split('::')[2].strip("\"").split('|'):
                if genre not in genre_dict:
                    genre_dict[genre.strip('\n')] = 0
        # genre_dict = dict([genre for _ in movies for genre in _.split('::')[2].strip("\"").split('|')])
        name2genre = { _.split('::')[1].strip("\""):  [i.strip('\n') for i in _.split('::')[2].strip("\"").split('|')] for _ in movies}
        with open( 'name2genre.json', 'w') as json_file:
            json.dump(name2genre, json_file, indent=4)
        with open('genre_dict.json', 'w') as json_file:
            json.dump(genre_dict, json_file, indent=4)
        return name2genre, genre_dict
    name2genre, genre_dict = get_genre_dict()





    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    # Check if parameter passed or if set within environ
    use_wandb = len(wandb_project) > 0 or (
        "WANDB_PROJECT" in os.environ and len(os.environ["WANDB_PROJECT"]) > 0
    )
    # Only overwrite environ if wandb param passed
    if len(wandb_project) > 0:
        os.environ["WANDB_PROJECT"] = wandb_project
    if len(wandb_watch) > 0:
        os.environ["WANDB_WATCH"] = wandb_watch
    if len(wandb_log_model) > 0:
        os.environ["WANDB_LOG_MODEL"] = wandb_log_model
    os.environ["WANDB_DISABLED"] = "true"
    model = LlamaForCausalLM.from_pretrained(
        base_model,
        # load_in_8bit=True,
        torch_dtype=torch.float16,
        device_map=device_map,
    )
    # model.set_tau(tau)
    tokenizer = LlamaTokenizer.from_pretrained(base_model)

    tokenizer.pad_token_id = (
        0  # unk. we want this to be different from the eos token
    )
    tokenizer.padding_side = "left"  # Allow batched inference

    def tokenize(prompt, add_eos_token=True):
        # there's probably a way to do this with the tokenizer settings
        # but again, gotta move fast
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding=False,
            return_tensors=None,
        )
        if (
            result["input_ids"][-1] != tokenizer.eos_token_id
            and len(result["input_ids"]) < cutoff_len
            and add_eos_token
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_maDELETE_ME"].append(1)

        result["labels"] = result["input_ids"].copy()

        return result

    def generate_and_tokenize_prompt(data_point):
        full_prompt = generate_prompt(data_point)
        tokenized_full_prompt = tokenize(full_prompt)
        if not train_on_inputs:
            user_prompt = generate_prompt({**data_point, "output": ""})
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            tokenized_full_prompt["labels"] = [
                -100
            ] * user_prompt_len + tokenized_full_prompt["labels"][
                user_prompt_len:
            ]  # could be sped up, probably
        return tokenized_full_prompt

    # model = prepare_model_for_int8_training(model)
    # model = prepare_model_for_kbit_training(model)

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        taDELETE_ME_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)

    def get_train_weight(data,name2genre:dict,genre_dict:dict,w_dict):
        weight = []
        target_item = data['output'].strip("\n").strip("\"")
        if target_item in name2genre :
            genres = name2genre[target_item]
            for genre in genres:
                if genre in genre_dict:
                    weight.append(w_dict[genre])
            if len(weight)>0:
                weight = sum(weight) / len(weight)
                return {"weight":weight}
            else:
                return {"weight":1}
        else:
            return {"weight":1}
    train_data_list = []
    val_data_list = []

    for path in train_data_path:
        if path.endswith(".json"):
            train_data_list.append(load_dataset("json", data_files=path))
        else:
            train_data_list.append(load_dataset(path))

    for path in val_data_path:
        if path.endswith(".json"):
            val_data_list.append(load_dataset("json", data_files=path))
        else:
            val_data_list.append(load_dataset(path))






    for i in range(len(train_data_list)):
        train_data_list[i]["train"] = train_data_list[i]["train"].shuffle(seed=seed).select(range(sample)) if sample > -1 else train_data_list[i]["train"].shuffle(seed=seed)
        train_data_list[i]["train"] = train_data_list[i]["train"].shuffle(seed=seed)

        data_list = train_data_list[i]["train"].to_list()
        with open("train_movie_2048_seed0.json", "w", encoding="utf-8") as f:
            json.dump(data_list, f, ensure_ascii=False, indent=2)
        w_dict = weight_dict(category,test_data=read_json('train_movie_2048_seed0.json'),name2genre=name2genre,genre_dict=genre_dict)
        train_data_list[i] = train_data_list[i].map(lambda x: get_train_weight(x,name2genre=name2genre,genre_dict=genre_dict,w_dict=w_dict))
        # train_data_list[i] = train_data_list[i].map(lambda x: generate_and_tokenize_prompt(x))
        train_data_list[i]["train"] = train_data_list[i]["train"].map(
            lambda x: {**generate_and_tokenize_prompt(x), "weight": x["weight"]}
        )
    for i in range(len(val_data_list)):

        w_dict = weight_dict(category,test_data=read_json(val_data_path[0]),name2genre=name2genre,genre_dict=genre_dict)
        val_data_list[i] = val_data_list[i].map(lambda x: get_train_weight(x,name2genre=name2genre,genre_dict=genre_dict,w_dict=w_dict))
        # val_data_list[i] = val_data_list[i].map(lambda x: generate_and_tokenize_prompt(x))
        val_data_list[i] = val_data_list[i].map(
            lambda x: {**generate_and_tokenize_prompt(x), "weight": x["weight"]}
        )
    train_data = concatenate_datasets([_["train"] for _ in train_data_list])
    val_data = concatenate_datasets([_["train"] for _ in val_data_list])


        




    # train_data = train_data.shuffle(seed=42)[:sample] if sample > -1 else train_data
    # print(len(train_data))
    if resume_from_checkpoint:
        # Check the available weights and load them
        checkpoint_name = os.path.join(
            resume_from_checkpoint, "pytorch_model.bin"
        )  # Full checkpoint
        if not os.path.exists(checkpoint_name):
            checkpoint_name = os.path.join(
                resume_from_checkpoint, "adapter_model.bin"
            )  # only LoRA model - LoRA config above has to fit
            resume_from_checkpoint = (
                False  # So the trainer won't try loading its state
            )
        # The two files above have a different name depending on how they were saved, but are actually the same.
        if os.path.exists(checkpoint_name):
            print(f"Restarting from {checkpoint_name}")
            adapters_weights = torch.load(checkpoint_name)
            model = set_peft_model_state_dict(model, adapters_weights)
        else:
            print(f"Checkpoint {checkpoint_name} not found")

    model.print_trainable_parameters()  # Be more transparent about the % of trainable params.

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    class WeightedTrainer(transformers.Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            weights = inputs.pop("weight")  # 样本权重
            labels = inputs["labels"]
            outputs = model(**inputs)

            logits = outputs.get("logits")
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            loss = loss.view(weights.shape[0], -1).mean(dim=1)
            weighted_loss = (loss * weights).mean()

            return (weighted_loss, outputs) if return_outputs else weighted_loss
        def _remove_unused_columns(self, dataset, description=None):
            # 明确告诉 Trainer 不要移除 weight 字段
            if not self.args.remove_unused_columns:
                return dataset
            self._set_signature_columns_if_needed()
            signature_columns = self._signature_columns
            if "weight" not in signature_columns:
                signature_columns.append("weight")
            ignored_columns = list(set(dataset.column_names) - set(signature_columns))
            if len(ignored_columns) > 0:
                dset_description = "" if description is None else f"in the {description} set"
                warnings.warn(
                    f"The following columns {ignored_columns} are ignored {dset_description} because they are not expected by the model: {signature_columns}."
                )
            return dataset.remove_columns(ignored_columns)

    trainer = WeightedTrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        args=transformers.TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=20,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            fp16=True,
            logging_steps=8,
            optim="adamw_torch",
            evaluation_strategy="epoch",
            save_strategy="epoch",
            output_dir=output_dir,
            save_total_limit=1,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to=None,
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        # callbacks = [EarlyStoppingCallback(early_stopping_patience=10)] # 5 
                   #  weight_decay=weight_decay,
    )
    model.config.use_cache = False

    old_state_dict = model.state_dict
    # model.state_dict = (
    #     lambda self, *_, **__: get_peft_model_state_dict(
    #         self, old_state_dict()
    #     )
    # ).__get__(model, type(model))

    if torch.__version__ >= "2" and sys.platform != "win32":
        model = torch.compile(model)

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    model.save_pretrained(output_dir, safe_serialization=False)

    print(
        "\n If there's a warning about missing keys above, please disregard :)"
    )


def generate_prompt(data_point):
    # sorry about the formatting disaster gotta move fast
    if data_point["input"]:
        return f"""Below is an instruction that describes a taDELETE_ME, paired with an input that provides further context. Write a response that appropriately completes the request. 

### Instruction:
{data_point["instruction"]}

### Input:
{data_point["input"]}

### Response:
{data_point["output"]}"""
    else:
        return f"""Below is an instruction that describes a taDELETE_ME. Write a response that appropriately completes the request.  

### Instruction:
{data_point["instruction"]}

### Response:
{data_point["output"]}"""


if __name__ == "__main__":
    fire.Fire(train)
