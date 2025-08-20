import os
os.environ['TRANSFORMERS_CACHE'] = '/home/data2/xiaoyu/cache'
import sys
from typing import List
import fire
import torch
import transformers
from datasets import load_dataset
import pandas as pd
import numpy as np
import random
"""
Unused imports:
import torch.nn as nn
import bitsandbytes as bnb
"""
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig, TrainingArguments, Trainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq, Seq2SeqTrainer

try:
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        LlamaTokenizer,
        LlamaForCausalLM,
        AutoModel,
        AutoModelForSeq2SeqLM,
    )
except ImportError:
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        LLaMATokenizer,
        LLamaForCausalLM,
        AutoModel,
        AutoModelForSeq2SeqLM,
    )

from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    # prepare_model_for_int8_training,
    set_peft_model_state_dict,
)
from transformers import LlamaForCausalLM, LlamaTokenizer

import os

def prepare_training_set():
    dataset = 'ml_small_2018_1m'
    sample_user_len = 300
    # Loading the datasets
    if dataset == 'ml_small_2018':
        train_df = pd.read_csv('../data/dataset/ml_small_2018/splitting/0/subset_train_200.tsv', delimiter='\t', header = None, names=['userid', 'itemid', 'score'])
        test_df = pd.read_csv('../data/dataset/ml_small_2018/splitting/0/test.tsv', delimiter='\t', header = None, names=['userid', 'itemid', 'score', 'timestamp'])
        print(train_df)
        print(test_df)
        movie_df = pd.read_csv('../data/dataset/ml_small_2018/movies.csv', sep=',', header=0,
                                 names=['movieId', 'title', 'genres'], usecols=['movieId', 'title'])
        print(movie_df)
        training_data_file_path = f'../data/dataset/ml_small_2018/splitting/0/training_split_{sample_user_len}_user.csv'

    elif dataset == 'ml_small_2018_1m':
            



        train_df = pd.read_csv('../data/dataset/ml_1m/filtered_200_train_df.csv', sep='\t',
                    header=None, names=['userid', 'itemid', 'score'])


        test_df = pd.read_csv('../data/dataset/ml_1m/filtered_200_test_df.csv', sep='\t',
                            header=None, names=['userid', 'itemid', 'score'])


        movie_df = pd.read_table('../data/dataset/ml_1m/ml-1m/movies.dat', sep='::', header=None, names=['movieId', 'title', 'genres'], engine = 'python', encoding='ISO-8859-1')

        training_data_file_path = f'../data/dataset/ml_1m/training_split_{sample_user_len}.csv'

    
    
        print(train_df)
        print(test_df)
    # Merging datasets by 'userid' and 'itemid'
    train_merged = pd.merge(train_df, movie_df, left_on='itemid', right_on='movieId', how='left')
    test_merged = pd.merge(test_df, movie_df, left_on='itemid', right_on='movieId', how='left')


    # Getting a random sample of 100 users from the training data
    sample_users = train_merged['userid'].drop_duplicates().sample(sample_user_len, random_state=42)

    sample_users_df = sample_users.to_frame()
    print(sample_users_df)

    # Saving the sampled user ids to a file
    sample_users_file_path = f'./sample/{dataset}_sample_training_users.txt'
    sample_users_df.to_csv(sample_users_file_path, index=False, header=False)

    # Preparing the training data
    training_data = []
    for user in sample_users:
        # Get all items from the train and test sets for this user
        train_items = train_merged[train_merged['userid'] == user][['title', 'itemid', 'score']]
        test_items = test_merged[test_merged['userid'] == user][['title', 'itemid', 'score']]
        
        # Combine the data
        combined_data = pd.concat([train_items, test_items], keys=['train', 'test']).reset_index(drop=True)
        if len(test_items) == 0:
            continue
        
        # Format the output as described
        formatted_output = [user, ", ".join([f"{row['title']} {int(row['score'])}/5" for _,row in train_items.iterrows()]), ", ".join([f" {row['title']}" for i, row in test_items.iterrows()]) ]

        # formatted_output = f"{user}\t" + ", ".join([f"{row['title']} {int(row['score'])}/5" for _, row in combined_data.iterrows()])
        training_data.append(formatted_output)

    # Saving the training data to a file
    
    training_data = pd.DataFrame(training_data, columns=['Userid', 'Training', 'Test'])
    training_data.to_csv(training_data_file_path, index=False, sep = '\t')
    # with open(training_data_file_path, 'w') as f:
    #     for line in training_data:
    #         f.write(line + '\n')

    (sample_users_file_path, training_data_file_path)

def train(
    # model/data params
    inference_domain: str = "",
    base_model: str = "llama2",  # the only required argument
    model_path: str= "meta-llama/Llama-2-7b-DELETE_ME",
    data_path: str = "yahma/alpaca-cleaned",
    
    # training hyperparams
    batch_size: int = 32,
    micro_batch_size: int = 4,
    num_epochs: int = 30,
    learning_rate: float = 3e-4,
    cutoff_len: int = 512,
    val_set_size: int = 30,
    # lora hyperparams
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: List[str] = [
        "q_proj",
        "v_proj",
    ],
    # llm hyperparams
    train_on_inputs: bool = False,  # if False, maDELETE_MEs out inputs in loss
    add_eos_token: bool = True,
    group_by_length: bool = False,  # faster, but produces an odd training loss curve
    # wandb params
    wandb_project: str = "recs",
    wandb_run_name: str = "",
    wandb_watch: str = "",  # options: false | gradients | all
    wandb_log_model: str = "",  # options: false | true
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    prompt_template_name: str = "alpaca",  # The prompt template to use, will default to alpaca.
):
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print(
            f"Training Alpaca-LoRA model with params:\n"
            f"base_model: {base_model}\n"
            f"data_path: {data_path}\n"
            f"batch_size: {batch_size}\n"
            f"micro_batch_size: {micro_batch_size}\n"
            f"num_epochs: {num_epochs}\n"
            f"learning_rate: {learning_rate}\n"
            f"cutoff_len: {cutoff_len}\n"
            f"val_set_size: {val_set_size}\n"
            f"lora_r: {lora_r}\n"
            f"lora_alpha: {lora_alpha}\n"
            f"lora_dropout: {lora_dropout}\n"
            f"lora_target_modules: {lora_target_modules}\n"
            f"train_on_inputs: {train_on_inputs}\n"
            f"add_eos_token: {add_eos_token}\n"
            f"group_by_length: {group_by_length}\n"
            f"wandb_project: {wandb_project}\n"
            f"wandb_run_name: {wandb_run_name}\n"
            f"wandb_watch: {wandb_watch}\n"
            f"wandb_log_model: {wandb_log_model}\n"
            f"resume_from_checkpoint: {resume_from_checkpoint or False}\n"
            f"prompt template: {prompt_template_name}\n"
        )
    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='huggyllama/llama-7b'"
    dataset = 'ml_small_2018_1m'
    if dataset == 'ml_small_2018':
        output_dir = os.path.join('../checkpoints/llama2_top/', '_'.join(map(str, [100, num_epochs])))
        data_path_list = '../data/dataset/ml_small_2018/splitting/0/training_split_100_user.csv'

    elif dataset == 'ml_small_2018_1m':
        output_dir = os.path.join('../checkpoints/ml_small_2018_1m/llama2_top/', '_'.join(map(str, [100, num_epochs])))
        data_path_list = f'../data/dataset/ml_1m/training_split_300.csv'
        

    gradient_accumulation_steps = batch_size // micro_batch_size
    prepare_training_set()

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

    # model = LlamaForCausalLM.from_pretrained(
    #     '/home/data2/xiaoyu/llama-2-7b-chat-DELETE_ME',
    #     load_in_8bit=True,
    #     torch_dtype=torch.float16,
    #     device_map=device_map,
    # )
    # #tokenizer = LlamaTokenizer.from_pretrained(base_model)
    # tokenizer = LlamaTokenizer.from_pretrained('/home/data2/xiaoyu/llama-2-7b-chat-DELETE_ME')

    tokenizer = AutoTokenizer.from_pretrained(
            # 'meta-llama/Meta-Llama-3.1-8B', 
            model_path,
            cache_dir='/home/data1/qijiong/cache/huggingface/hub',
            use_auth_token='DELETE_ME_ajqljWpTvhIdBJwahiErSFejPARflbOYVa'
        )

    model = AutoModelForCausalLM.from_pretrained(
        # 'meta-llama/Meta-Llama-3.1-8B', 
        model_path,
        cache_dir='/home/data1/qijiong/cache/huggingface/hub',
        use_auth_token='DELETE_ME_ajqljWpTvhIdBJwahiErSFejPARflbOYVa'
        )


    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    print("pre-trained model's BOS EOS and PAD token id:",bos,eos,pad," => It should be 1,2,none")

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


    def generate_and_tokenize_prompt(data_point, taDELETE_ME = 'topn'):
        if taDELETE_ME == 'topn':

        # print(data_point)
        # 'Userid', 'Training', 'Test'
            system_prompt = """[Instruction] Given a user's viewing history, as a Recommender System, you are required to generate a list of the top 20 movie recommendations, ensuring no repetitions from the viewed titles. Adhere to the following format:
    1.Format the list as a numbered list from 1 to 20.
    2.Each entry must include the movie's title followed by the year of release, formatted as: Movie Title (Year).
    3.Present each recommendation on a new line.
    4.Ensure that no movies from the user's viewing history are included in this list
    5.The list must contain exactly 20 entries.
    """

            message = data_point['Training']
            output = '\n'.join([f'{i+1}. {movie}' for i, movie in enumerate(data_point['Test'].split(', ')[:20])])
            full_prompt = f"{system_prompt}\n[User's viewing history]: {message} . The output list should strictly comply with the limit of 20 entries and not include any titles from the user's viewing history \n[Output]:" + output
                
            # print(full_prompt)
            user_prompt = f"{system_prompt}\n[User's viewing history]: {message} . The output list should strictly comply with the limit of 20 entries and not include any titles from the user's viewing history \n[Output]:" 

        elif taDELETE_ME == 'seq':
            system_prompt = """[Instruction] Given a user's viewing history, as a Recommender System, you are required to generate the next movie recommendation, ensuring no repetitions from the viewed titles. Provide only one recommendation movie."""
            message = data_point['Training']
            output = data_point['Test'].split(', ')[0]
            full_prompt = f"{system_prompt}\n[User's viewing history]: {message} \n[Output]:" + output
                
            # print(full_prompt)
            user_prompt = f"{system_prompt}\n[User's viewing history]: {message} \n[Output]:"
            # print(full_prompt) 
            # print(user_prompt)
        elif taDELETE_ME == 'simu':
            if random.random() > 0.5:
                system_prompt = """[Instruction] Given a user's viewing history, as a Recommender System, you are required to generate a list of the top 20 movie recommendations, ensuring no repetitions from the viewed titles. Adhere to the following format:
    1.Format the list as a numbered list from 1 to 20.
    2.Each entry must include the movie's title followed by the year of release, formatted as: Movie Title (Year).
    3.Present each recommendation on a new line.
    4.Ensure that no movies from the user's viewing history are included in this list
    5.The list must contain exactly 20 entries.
    """

                message = data_point['Training']
                output = '\n'.join([f'{i+1}. {movie}' for i, movie in enumerate(data_point['Test'].split(', ')[:20])])
                full_prompt = f"{system_prompt}\n[User's viewing history]: {message} . The output list should strictly comply with the limit of 20 entries and not include any titles from the user's viewing history \n[Output]:" + output
                    
                # print(full_prompt)
                user_prompt = f"{system_prompt}\n[User's viewing history]: {message} . The output list should strictly comply with the limit of 20 entries and not include any titles from the user's viewing history \n[Output]:" 
            else:
                system_prompt = """[Instruction] Given a user's viewing history, as a Recommender System, you are required to generate the next movie recommendation, ensuring no repetitions from the viewed titles. Provide only one recommendation movie."""
                message = data_point['Training']
                output = data_point['Test'].split(', ')[0]
                full_prompt = f"{system_prompt}\n[User's viewing history]: {message} \n[Output]:" + output
                user_prompt = f"{system_prompt}\n[User's viewing history]: {message} \n[Output]:" 

            

        
        tokenized_full_prompt = tokenize(full_prompt)
        if not train_on_inputs:

            tokenized_user_prompt = tokenize(
                user_prompt, add_eos_token=add_eos_token
            )
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            if add_eos_token:
                user_prompt_len -= 1

            tokenized_full_prompt["labels"] = [
                -100
            ] * user_prompt_len + tokenized_full_prompt["labels"][
                user_prompt_len:
            ]  # could be sped up, probably
        return tokenized_full_prompt
        

    # model = prepare_model_for_int8_training(model)

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        taDELETE_ME_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    
    
    if data_path_list[0].endswith(".json") or data_path_list[0].endswith(".jsonl"):
        data = load_dataset("json", data_files=data_path_list)
    else:
        data = load_dataset("csv",data_files = data_path_list, delimiter = '\t')

    data['train'] = data['train'].shuffle(seed=42)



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
            set_peft_model_state_dict(model, adapters_weights)
        else:
            
            print(f"Checkpoint {checkpoint_name} not found")
            exit()

    model.print_trainable_parameters()  # Be more transparent about the % of trainable params.
    if val_set_size > 0:
        train_val = data["train"].train_test_split(
            test_size=val_set_size, shuffle=True, seed=42
        )
        train_data = (
            train_val["train"].shuffle().map(generate_and_tokenize_prompt)
        )
        val_data = (
            train_val["test"].shuffle().map(generate_and_tokenize_prompt)
        )
    else:
        train_data = data["train"].shuffle().map(generate_and_tokenize_prompt)
        val_data = None

    if not ddp and torch.cuda.device_count() > 1:
        # keeps Trainer from trying its own DataParallelism when more than 1 gpu is available
        model.is_parallelizable = True
        model.model_parallel = True

    trainer = transformers.Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        args=transformers.TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=100,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            fp16=True,
            logging_steps=10,
            optim="adamw_torch",
            evaluation_strategy="steps" if val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=200 if val_set_size > 0 else None,
            save_steps=200,
            output_dir=output_dir,
            save_total_limit=3,
            load_best_model_at_end=True if val_set_size > 0 else False,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to="wandb" if use_wandb else None,
            run_name=wandb_run_name if use_wandb else None,
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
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

    # model.save_pretrained(output_dir)
    model.save_pretrained(output_dir, safe_serialization=False)
    print(f'saving at {output_dir}')

    print(
        "\n If there's a warning about missing keys above, please disregard :)"
    )



if __name__ == "__main__":
    fire.Fire(train)
    # prepare_training_set()
