#!/usr/bin/env python3
"""
Quick test script to verify all models work correctly
"""
import requests
import subprocess
import time
import threading
import os

def test_model_loading():
    """Test if models can be loaded"""
    print("=== Testing Model Loading ===")
    
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    models_to_test = [
        "../models/sft-model",
        "../models/rlhf-model"
    ]
    
    for model_path in models_to_test:
        if os.path.exists(model_path):
            try:
                print(f"Loading {model_path}...")
                tokenizer = AutoTokenizer.from_pretrained(model_path)
                model = AutoModelForCausalLM.from_pretrained(model_path)
                print(f"✅ {model_path} loaded successfully!")
            except Exception as e:
                print(f"❌ Error loading {model_path}: {e}")
        else:
            print(f"❌ {model_path} not found")

def test_generation():
    """Test model generation"""
    print("\n=== Testing Model Generation ===")
    
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    
    models_to_test = [
        ("SFT Model", "../models/sft-model"),
        ("RLHF Model", "../models/rlhf-model")
    ]
    
    test_prompt = "What is machine learning?"
    
    for name, model_path in models_to_test:
        if os.path.exists(model_path):
            try:
                print(f"\n--- {name} ---")
                tokenizer = AutoTokenizer.from_pretrained(model_path)
                model = AutoModelForCausalLM.from_pretrained(model_path)
                
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                
                # Format prompt
                formatted_prompt = f"User: {test_prompt}\nAssistant:"
                inputs = tokenizer.encode(formatted_prompt, return_tensors="pt")
                
                # Generate
                with torch.no_grad():
                    outputs = model.generate(
                        inputs,
                        max_new_tokens=50,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tokenizer.pad_token_id
                    )
                
                response = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
                print(f"Response: {response.strip()}")
                
            except Exception as e:
                print(f"❌ Error with {name}: {e}")

def test_server_startup():
    """Test if the server can start"""
    print("\n=== Testing Server Startup ===")
    
    try:
        # Start server in background
        process = subprocess.Popen([
            "python", "transformers_server.py", 
            "--model_path", "../models/rlhf-model",
            "--mode", "serve",
            "--port", "8001"  # Use different port
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        # Wait a bit for server to start
        time.sleep(5)
        
        # Test health endpoint
        try:
            response = requests.get("http://localhost:8001/health", timeout=5)
            if response.status_code == 200:
                print("✅ Server started successfully!")
                print("✅ Health check passed!")
            else:
                print(f"❌ Server health check failed: {response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"❌ Could not connect to server: {e}")
        
        # Test chat endpoint
        try:
            response = requests.post(
                "http://localhost:8001/chat",
                json={"message": "Hello!"},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Chat API works! Response: {data.get('response', '')[:50]}...")
            else:
                print(f"❌ Chat API failed: {response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"❌ Chat API error: {e}")
        
        # Cleanup
        process.terminate()
        process.wait()
        
    except Exception as e:
        print(f"❌ Server test failed: {e}")

if __name__ == "__main__":
    print("🤖 RLHF DistilGPT-2 Chatbot Test Suite")
    print("=" * 50)
    
    # Change to correct directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    test_model_loading()
    test_generation()
    test_server_startup()
    
    print("\n" + "=" * 50)
    print("🎉 Testing complete!")
    print("\nTo use the chatbot:")
    print("1. Interactive: python transformers_server.py --mode chat")
    print("2. API Server: python transformers_server.py --mode serve")
    print("3. vLLM (if available): python vllm_server.py --mode chat")