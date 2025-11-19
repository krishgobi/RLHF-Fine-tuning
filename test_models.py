#!/usr/bin/env python3
"""
Simple test script to debug model generation issues
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def test_model(model_path, test_prompts):
    print(f"Testing model: {model_path}")
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Model loaded. Vocab size: {tokenizer.vocab_size}")
    print(f"EOS token: {tokenizer.eos_token} (id: {tokenizer.eos_token_id})")
    print(f"PAD token: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")
    
    for prompt in test_prompts:
        print(f"\n--- Testing prompt: '{prompt}' ---")
        
        # Format prompt
        formatted_prompt = f"User: {prompt}\nAssistant:"
        
        # Tokenize with attention mask
        encoding = tokenizer(formatted_prompt, return_tensors="pt", padding=True, truncation=True)
        inputs = encoding['input_ids']
        attention_mask = encoding['attention_mask']
        print(f"Input length: {inputs.shape[-1]} tokens")
        
        # Generate with different parameters
        try:
            outputs = model.generate(
                inputs,
                attention_mask=attention_mask,
                max_new_tokens=30,
                do_sample=True,
                temperature=0.8,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                no_repeat_ngram_size=3,
                num_return_sequences=1
            )
            
            # Decode full output
            full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"Full output: '{full_text}'")
            
            # Decode only new tokens
            response = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
            print(f"Response only: '{response.strip()}'")
            
        except Exception as e:
            print(f"Error during generation: {e}")

if __name__ == "__main__":
    test_prompts = [
        "What is machine learning?",
        "Hello",
        "How are you?"
    ]
    
    # Test both models
    print("=" * 50)
    print("TESTING SFT MODEL")
    print("=" * 50)
    test_model("../models/sft-model", test_prompts)
    
    print("\n" + "=" * 50)
    print("TESTING RLHF MODEL")
    print("=" * 50)
    test_model("../models/rlhf-model", test_prompts)