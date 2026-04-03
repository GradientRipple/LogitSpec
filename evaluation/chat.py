import argparse
import sys
import os
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer
from model.logitspec.logitspec import logitspec_generate
from model.logitspec.modeling_llama_kv import LlamaForCausalLM


def chat_logitspec(
    model,
    tokenizer,
    max_new_tokens=512,
    temperature=0.0,
    max_ngram_size=3,
    num_pred_tokens=20,
    draft_tree_capacity=64,
    use_logitspec=True,
):
    print("=" * 60)
    mode = "LogitSpec" if use_logitspec else "Baseline (No Acceleration)"
    print(f"Interactive Chat - {mode}")
    print("Type 'quit' or 'exit' to end the conversation")
    print("Type 'clear' to clear conversation history")
    print("Type 'stats' to view speed statistics")
    print("=" * 60)
    
    conv_history = []
    stats = {"total_tokens": 0, "total_time": 0, "requests": 0}
    
    while True:
        user_input = input("\n👤 You: ")
        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye!")
            break
        if user_input.lower() == "clear":
            conv_history = []
            print("Conversation history cleared")
            continue
        if user_input.lower() == "stats":
            if stats["requests"] > 0:
                avg_speed = stats["total_tokens"] / stats["total_time"]
                print(f"\n📊 Speed Statistics:")
                print(f"   Total Requests: {stats['requests']}")
                print(f"   Total Generated Tokens: {stats['total_tokens']}")
                print(f"   Total Time: {stats['total_time']:.2f}s")
                print(f"   Average Speed: {avg_speed:.2f} token/s")
            else:
                print("\nNo statistics available yet")
            continue
        
        if not user_input.strip():
            continue
            
        conv_history.append({"role": "user", "content": user_input})
        
        prompt = tokenizer.apply_chat_template(
            conv_history, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs.input_ids.to(model.device)
        
        start_time = time.time()
        
        if use_logitspec:
            output_ids, idx, accept_length_list = logitspec_generate(
                model=model,
                input_ids=input_ids,
                max_length=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                temperature=temperature,
                max_ngram_size=max_ngram_size,
                num_pred_tokens=num_pred_tokens,
                draft_tree_capacity=draft_tree_capacity,
            )
        else:
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=temperature > 0,
            )
        
        elapsed_time = time.time() - start_time
        
        input_len = input_ids.shape[1]
        response_ids = output_ids[0][input_len:]
        
        if tokenizer.eos_token_id in response_ids.tolist():
            eos_idx = response_ids.tolist().index(tokenizer.eos_token_id)
            response_ids = response_ids[:eos_idx]
        
        response = tokenizer.decode(response_ids, skip_special_tokens=True)
        print(response)
        
        num_tokens = len(response_ids)
        tokens_per_sec = num_tokens / elapsed_time if elapsed_time > 0 else 0
        print(f"\n   ⏱️ {elapsed_time:.2f}s | {num_tokens} tokens | {tokens_per_sec:.2f} token/s")
        
        stats["total_tokens"] += num_tokens
        stats["total_time"] += elapsed_time
        stats["requests"] += 1
        
        conv_history.append({"role": "assistant", "content": response})


def main():
    parser = argparse.ArgumentParser(description="LogitSpec Interactive Chat")
    parser.add_argument("--model-path", type=str, required=True, help="Model path")
    parser.add_argument("--model-id", type=str, default=None, help="Model ID (compatible parameter)")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--max-ngram-size", type=int, default=3, help="Max n-gram size")
    parser.add_argument("--num-pred-tokens", type=int, default=20, help="Number of tokens to predict per branch")
    parser.add_argument("--draft-tree-capacity", type=int, default=64, help="Draft tree capacity")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float32", "float64", "float16", "bfloat16"])
    parser.add_argument("--use-logitspec", action="store_true", default=True, help="Use LogitSpec acceleration (enabled by default)")
    parser.add_argument("--no-logitspec", action="store_true", default=False, help="Disable LogitSpec, use standard inference")
    
    args = parser.parse_args()
    
    use_logitspec = not args.no_logitspec
    
    dtype_map = {
        "float32": torch.float32,
        "float64": torch.float64,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    
    print(f"Loading model: {args.model_path}")
    model = LlamaForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.dtype],
        low_cpu_mem_usage=True,
        device_map="auto"
    )
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if not hasattr(tokenizer, "pad_token_id") or tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    mode = "LogitSpec" if use_logitspec else "Baseline (No Acceleration)"
    print(f"Model loaded! Mode: {mode}\n")
    
    chat_logitspec(
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        max_ngram_size=args.max_ngram_size,
        num_pred_tokens=args.num_pred_tokens,
        draft_tree_capacity=args.draft_tree_capacity,
        use_logitspec=use_logitspec,
    )


if __name__ == "__main__":
    main()