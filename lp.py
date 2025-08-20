from transformers.generation import LogitsProcessor
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union
import math
import numpy as np
import torch
from transformers import BeamSearchScorer
from transformers.utils import add_start_docstrings
import json
LOGITS_PROCESSOR_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. [What are input IDs?](../glossary#input-ids)
        scores (`torch.FloatTensor` of shape `(batch_size, config.vocab_size)`):
            Prediction scores of a language modeling head. These can be logits for each vocabulary when not using beam
            search or log softmax for each vocabulary token when using beam search

    Return:
        `torch.FloatTensor` of shape `(batch_size, config.vocab_size)`: The processed prediction scores.

"""


def get_hash(x):
    x = [str(_) for _ in x]
    return '-'.join(x)

def prefix_allowed_tokens_fn(batch_id, input_ids, hash_dict):

    hash_number = get_hash(input_ids.tolist())
    if hash_number in hash_dict:
        return hash_dict[hash_number]
    return []



def custom_length_penalty(sequence, log_prob, alpha=1.0, penalty_map=None):
    """
    Custom length penalty function for specific sequences.
    
    Parameters:
    - sequence (list[int]): Tokenized sequence (list of token IDs).
    - log_prob (float): Log probability of the sequence.
    - alpha (float): Default length penalty factor.
    - penalty_map (dict): A dictionary mapping specific sequences or conditions to custom penalties.
                          Example: {tuple([1, 2, 3]): 0.5, tuple([4, 5]): 1.5}
    
    Returns:
    - float: Adjusted score with custom length penalty.
    """
    # Default length penalty
    sequence_length = len(sequence)
    penalty = ((5 + sequence_length) / 6) ** alpha

    # Apply custom penalty if sequence matches
    if penalty_map:
        for key, custom_penalty in penalty_map.items():
            if isinstance(key, tuple) and tuple(sequence[:len(key)]) == key:
                penalty *= custom_penalty
                break  # Use the first matched rule

    # Adjust score
    adjusted_score = log_prob / penalty
    return adjusted_score


# Example usage
penalty_map = {
    tuple([1, 2, 3]): 0.8,  # Apply a lower penalty for sequences starting with [1, 2, 3]
    tuple([4, 5]): 1.2,     # Apply a higher penalty for sequences starting with [4, 5]
}



class CustomBeamSearchScorer(BeamSearchScorer):
    def __init__(self, length_penalty_fn, map_dict_dir, *args, **kwargs):
        """
        Extends BeamSearchScorer to support a custom length penalty function.
        
        Parameters:
        - length_penalty_fn (callable): A function to compute custom length penalties.
                                        Should accept sequence length as input and return a penalty.
        """
        super().__init__(*args, **kwargs)
        self.length_penalty_fn = length_penalty_fn
        self.map_dict_dir = map_dict_dir

    def get_penalty_map(self,):
        with open(self.map_dict_dir, 'r') as json_file:
            self.penalty_map = json.load(json_file)

    def process(
        self,
        input_ids,
        next_scores,
        next_tokens,
        next_indices,
        pad_token_id=None,
        eos_token_id=None,
    ):
        beam_output = super().process(
            input_ids, next_scores, next_tokens, next_indices, pad_token_id, eos_token_id
        )
        adjusted_scores = []
        for idx, score in enumerate(next_scores):
            penalty = self.length_penalty_fn(input_ids.item())
            adjusted_scores.append(score * penalty)
        beam_output["next_beam_scores"] = torch.tensor(adjusted_scores, device=next_scores.device)
        return beam_output






class PrefixConstrainedLogitsProcessor(LogitsProcessor):

    def __init__(self, prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]], 
                num_beams: int, hash_dict: Dict, prompt_len: int):
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self._num_beams = num_beams
        self.hash_dict = hash_dict
        self.prompt_len = prompt_len

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        maDELETE_ME = torch.full_like(scores, -math.inf)
        # maDELETE_ME = torch.full_like(scores, -100)
        for batch_id, beam_sent in enumerate(input_ids.view(-1, self._num_beams, input_ids.shape[-1])):
            for beam_id, sent in enumerate(beam_sent):
                prefix_allowed_tokens = self._prefix_allowed_tokens_fn(batch_id, sent[sent !=0][self.prompt_len:], self.hash_dict)
                print(sent[-2:])
                if len(prefix_allowed_tokens) == 0:
                    # raise ValueError(
                    #     f"`prefix_allowed_tokens_fn` returned an empty list for batch ID {batch_id}."
                    #     f"This means that the constraint is unsatisfiable. Please check your implementation"
                    #     f"of `prefix_allowed_tokens_fn` "
                    # )
                    # todo 目前观察到的问题是会出现在结束，所以直接continue算了
                    # print(sent[-2:])
                    continue
                maDELETE_ME[batch_id * self._num_beams + beam_id, prefix_allowed_tokens] = 0

        scores_processed = scores + maDELETE_ME
        return scores_processed
    



class TokenCalLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        cal_scores: Dict,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]],
        num_beams: int,
        cal_scale: float,
        prompt_lens: int,
        tokenizer,
        Upper: int,
        Lower: int,

    ):
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self._num_beams = num_beams
        self.cal_scores = cal_scores
        self.cal_scale = cal_scale
        self.prompt_lens = prompt_lens
        self.tokenizer = tokenizer
        self.Upper = Upper
        self.Lower = Lower
        self.count = 0

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # print(f'第{self.count}个时间步')
        # print(torch.stack([input_ids[i, self.prompt_lens:] for i in range(4)]))
        
        # print('\n\n')

        #检验一下当前时间步是不是输出的
        # output_ids = torch.stack([input_ids[i, :] for i in range(self.prompt_lens)])
        scores = torch.nn.functional.log_softmax(scores, dim=-1)
        cal_scores = torch.full_like(scores, -float('inf')) #-float('inf')
        for batch_id, beam_sent in enumerate(input_ids.view(-1, self._num_beams, input_ids.shape[-1])):
        # for batch_id, beam_sent in enumerate(input_ids.view(self._num_beams, -1, input_ids.shape[-1])):
            for beam_id, sent in enumerate(beam_sent):
                # print(sent[self.prompt_lens:])
                hash_key = get_hash(sent[self.prompt_lens:].tolist())
                
                # values, indices = torch.topk(scores[batch_id * self._num_beams + beam_id], 10)
                

                
                if hash_key in self.cal_scores:
                    # print('cal_in')
                    hash_values = list(self.cal_scores[hash_key].values())
                    # print(list(self.cal_scores[hash_key].keys())[:10])
                    # top_10 = sorted(self.cal_scores[hash_key].items(), key=lambda item: item[1], reverse=True)[:10]
                    # top_10_tokens = [int(i[0]) for i in top_10]
                    # top_10_val = [math.log(i[1]) for i in top_10]
                    # top_10_val_pre = [scores[batch_id * self._num_beams + beam_id][i] for i in top_10_tokens]
                    # top_10 = [(i[])for i in top_10]
                    for token_id, p in self.cal_scores[hash_key].items():
                        if token_id == '10000000':
                            continue
                        if self.cal_scale == 0.0 :
                            cal_scores[batch_id * self._num_beams + beam_id, int(token_id)] = .0
                            continue
                        if p:
                            # upper = np.percentile(hash_values, self.Upper)
                            # lower = np.percentile(hash_values, self.Lower)
                            # cal_p = min(lower, max(p, upper))
                            # cal_score_token = cal_p ** self.cal_scale
                            # # cal_score_token = cal_p
                            # # cal_score_token = p ** self.cal_scale
                            # cal_scores[batch_id * self._num_beams + beam_id, int(token_id)] = math.log(cal_score_token) * self.cal_scale if cal_score_token else 0 
                            # 新的校准方法
                            if hash_values != '':
                                print('cal')
                            
                            cal_scores[batch_id * self._num_beams + beam_id, int(token_id)] = p * self.cal_scale
        self.count +=1
        out = scores + cal_scores
        return out
        

        # return scores
            

class D3Processor(LogitsProcessor):
    def __init__(
        self,
        cal_scores: Dict,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]],
        num_beams: int,
        cal_scale: float,
        prompt_lens: int,
        tokenizer,
        Upper: int,
        Lower: int,

    ):
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self._num_beams = num_beams
        self.cal_scores = cal_scores
        self.cal_scale = 0.0000
        self.prompt_lens = prompt_lens
        self.tokenizer = tokenizer
        self.Upper = Upper
        self.Lower = Lower
        self.count = 0

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # print(f'第{self.count}个时间步')
        # print(torch.stack([input_ids[i, self.prompt_lens:] for i in range(4)]))
        
        # print('\n\n')

        #检验一下当前时间步是不是输出的
        # output_ids = torch.stack([input_ids[i, :] for i in range(self.prompt_lens)])
        scores = torch.nn.functional.log_softmax(scores, dim=-1)
        maDELETE_ME = torch.full_like(scores, -1000000)

        cal_scores = torch.full_like(scores, -5) #-float('inf')
        
        # cal_scores = torch.full_like(scores, -math.inf)
        for batch_id, beam_sent in enumerate(input_ids.view(-1, self._num_beams, input_ids.shape[-1])):
        # for batch_id, beam_sent in enumerate(input_ids.view(self._num_beams, -1, input_ids.shape[-1])):
            for beam_id, sent in enumerate(beam_sent):
                # print(sent[self.prompt_lens:])
                hash_key = get_hash(sent[self.prompt_lens:].tolist())
                # prefix_allowed_tokens = list(self.cal_scores[hash_key].keys())
                # maDELETE_ME[batch_id * self._num_beams + beam_id, prefix_allowed_tokens] = 0

                if hash_key in self.cal_scores:
                    # print('cal_in')
                    
                    hash_values = list(self.cal_scores[hash_key].values())
                    # print(self.cal_scores[hash_key])
                    for token_id, p in self.cal_scores[hash_key].items():
                        if token_id == '10000000':
                            continue
                        if p:
                            try:
                                cal_scores[batch_id * self._num_beams + beam_id, int(token_id)] = math.log(p ) * self.cal_scale 
                            except:
                                pass
                # print(cal_scores[batch_id * self._num_beams + beam_id])
        # scores = scores + maDELETE_ME
        # out = self.cal_scale * (scores - cal_scores) + cal_scores
        # out = scores
        out = scores + cal_scores
        return out
        

        # return scores
            


class CFEnhancedLogitsProcessor(LogitsProcessor):

    def __init__(
        self,
        tokenizer,
        model,
        cf_logits,
        cf_dict,
        guidance_scale: float,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]],
        num_beams: int,
        unconditional_ids: Optional[torch.LongTensor] = None,
        unconditional_attention_maDELETE_ME: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = True,
    ):
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self.model = model
        self.unconditional_context = {
            "input_ids": unconditional_ids,
            "attention_maDELETE_ME": unconditional_attention_maDELETE_ME,
            "use_cache": use_cache,
            "past_key_values": None,
            "first_pass": True,
        }
        self._num_beams = num_beams
        self.guidance_scale = guidance_scale
        self.tokenizer = tokenizer
        self.cf_logits = cf_logits
        self.cf_dict = cf_dict
        self.count=0

    
    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scores = torch.nn.functional.log_softmax(scores, dim=-1)
        maDELETE_ME = torch.full_like(scores, -1000000)
        cf_score = torch.full_like(scores, 1.0)
        for batch_id, beam_sent in enumerate(input_ids.view(-1, self._num_beams, input_ids.shape[-1])):
            for beam_id, sent in enumerate(beam_sent):
                if self.count == 0:
                    hash_key = sent[-4:]
                else:
                    hash_key=sent[-self.count:]
                hash_key = hash_key.tolist()
                prefix_allowed_tokens = self._prefix_allowed_tokens_fn(batch_id, hash_key)

                if len(prefix_allowed_tokens) == 0:
                    continue 
                maDELETE_ME[batch_id * self._num_beams + beam_id, prefix_allowed_tokens] = 0

                temp = []
                if self.cf_logits is not None:
                    # print(self.cf_logits)
                    for allow_token in prefix_allowed_tokens:
                        if self.count == 0:
                            cf_key = [allow_token]
                        else:
                            cf_key = hash_key + [allow_token]
                        if get_hash(cf_key) in self.cf_dict:
                            hash_value = self.cf_dict[get_hash(cf_key)]
                        else:
                            continue
                        
                        sublogits = self.cf_logits[hash_value]
                        temp.append(sublogits.sum() + 1e-20) # max or sum
                    temp = torch.tensor(temp)
                    temp = temp / temp.sum()
                    cf_score[batch_id * self._num_beams + beam_id].scatter_(dim = -1, index=torch.tensor(prefix_allowed_tokens).to(cf_score.device), src=temp.to(cf_score.device))
        cf_score = torch.log(cf_score)
        cf_score = cf_score + maDELETE_ME
        self.count += 1

        if self.guidance_scale == 1:
            scores = scores + maDELETE_ME
            return scores
        scores = scores + maDELETE_ME
        out = self.guidance_scale * (scores - cf_score) + cf_score
        return out

