#!/usr/bin/env python3
"""
Quick test of the ChatBot without interactive mode
"""
from chat_with_transformers import ChatBot

def test_chatbot():
    print("Testing ChatBot...")
    
    # Test with RLHF model
    chatbot = ChatBot(model_path="../models/rlhf-model")
    
    test_prompts = [
        "What is AI?",
        "Hello, how are you?",
        "Tell me a short joke."
    ]
    
    for prompt in test_prompts:
        print(f"\nUser: {prompt}")
        response = chatbot.generate_response(prompt, max_new_tokens=50)
        print(f"Assistant: {response}")

if __name__ == "__main__":
    test_chatbot()