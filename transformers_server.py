# deploy/transformers_server.py
"""
Fallback deployment using transformers (Windows compatible)
Alternative to vLLM for Windows users
"""
import os
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from flask import Flask, request, jsonify
import json

class TransformersChatbot:
    def __init__(self, model_path: str, max_tokens: int = 512, temperature: float = 0.7, device: str = "auto"):
        """
        Initialize chatbot with transformers backend
        
        Args:
            model_path: Path to the trained model
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            device: Device to run on ('auto', 'cpu', 'cuda')
        """
        print(f"Loading model from: {model_path}")
        
        if not os.path.exists(model_path):
            raise ValueError(f"Model not found at {model_path}")
        
        # Determine device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )
        
        # Set pad_token if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Create pipeline
        self.pipeline = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if self.device == "cuda" else -1
        )
        
        # Generation parameters
        self.gen_kwargs = {
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "do_sample": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "no_repeat_ngram_size": 3,
        }
        
        print("Model loaded successfully!")
    
    def generate_response(self, prompt: str) -> str:
        """Generate response for a single prompt"""
        # Format prompt for chat
        formatted_prompt = f"User: {prompt}\nAssistant:"
        
        try:
            # Generate using pipeline
            outputs = self.pipeline(
                formatted_prompt,
                **self.gen_kwargs,
                return_full_text=False
            )
            
            # Extract response
            response = outputs[0]["generated_text"].strip()
            
            # Clean up response
            if "User:" in response:
                response = response.split("User:")[0].strip()
            
            if response.startswith("Assistant:"):
                response = response[10:].strip()
                
            return response if response else "I'm sorry, I couldn't generate a response."
        
        except Exception as e:
            print(f"Error generating response: {e}")
            return f"Error: {str(e)}"
    
    def update_generation_params(self, max_tokens: int = None, temperature: float = None):
        """Update generation parameters"""
        if max_tokens is not None:
            self.gen_kwargs["max_new_tokens"] = max_tokens
        if temperature is not None:
            self.gen_kwargs["temperature"] = temperature

def serve_api(model_path: str, host: str = "localhost", port: int = 8000):
    """Serve the model as an API compatible with vLLM format"""
    app = Flask(__name__)
    
    # Initialize chatbot
    chatbot = TransformersChatbot(model_path)
    
    @app.route('/v1/completions', methods=['POST'])
    def completions():
        try:
            data = request.json
            prompt = data.get('prompt', '')
            max_tokens = data.get('max_tokens', 512)
            temperature = data.get('temperature', 0.7)
            
            # Update generation params
            chatbot.update_generation_params(max_tokens, temperature)
            
            # Generate response
            response = chatbot.generate_response(prompt)
            
            return jsonify({
                'choices': [{
                    'text': response,
                    'index': 0,
                    'logprobs': None,
                    'finish_reason': 'stop'
                }],
                'model': data.get('model', 'rlhf-distilgpt2'),
                'usage': {
                    'prompt_tokens': len(prompt.split()),
                    'completion_tokens': len(response.split()),
                    'total_tokens': len(prompt.split()) + len(response.split())
                }
            })
        
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/chat', methods=['POST'])
    def chat():
        """Simple chat endpoint"""
        try:
            data = request.json
            message = data.get('message', '')
            
            response = chatbot.generate_response(message)
            
            return jsonify({
                'response': response,
                'status': 'success'
            })
        
        except Exception as e:
            return jsonify({'error': str(e), 'status': 'error'}), 500
    
    @app.route('/health', methods=['GET'])
    def health():
        """Health check endpoint"""
        return jsonify({'status': 'healthy', 'model_loaded': True})
    
    print(f"Starting Transformers API server on {host}:{port}")
    print(f"Completions endpoint: http://{host}:{port}/v1/completions")
    print(f"Chat endpoint: http://{host}:{port}/chat")
    print(f"Health check: http://{host}:{port}/health")
    print("\nExample curl commands:")
    print(f"""
# Completions API (vLLM compatible)
curl -X POST "http://{host}:{port}/v1/completions" \\
    -H "Content-Type: application/json" \\
    -d '{{
        "model": "rlhf-distilgpt2",
        "prompt": "What is machine learning?",
        "max_tokens": 100,
        "temperature": 0.7
    }}'

# Simple chat API
curl -X POST "http://{host}:{port}/chat" \\
    -H "Content-Type: application/json" \\
    -d '{{"message": "Hello, how are you?"}}'
""")
    
    app.run(host=host, port=port, debug=False)

def interactive_chat(model_path: str):
    """Interactive chat interface"""
    chatbot = TransformersChatbot(model_path)
    
    print("\n=== RLHF DistilGPT-2 Chatbot ===")
    print("Type 'quit', 'exit', or 'q' to end the conversation")
    print("=" * 40)
    
    while True:
        user_input = input("\nUser: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not user_input:
            continue
        
        try:
            response = chatbot.generate_response(user_input)
            print(f"Assistant: {response}")
        
        except Exception as e:
            print(f"Error: {e}")

def main():
    parser = argparse.ArgumentParser(description="Transformers RLHF DistilGPT-2 Chatbot")
    parser.add_argument("--model_path", default="../models/rlhf-model", 
                       help="Path to the trained model")
    parser.add_argument("--mode", choices=["chat", "serve"], default="chat",
                       help="Mode: interactive chat or API server")
    parser.add_argument("--host", default="localhost", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--max_tokens", type=int, default=512, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                       help="Device to run on")
    
    args = parser.parse_args()
    
    # Check if model exists, fallback to SFT model if RLHF doesn't exist
    if not os.path.exists(args.model_path):
        sft_path = "../models/sft-model"
        if os.path.exists(sft_path):
            print(f"RLHF model not found, using SFT model: {sft_path}")
            args.model_path = sft_path
        else:
            print("Error: No trained model found. Please train SFT or RLHF model first.")
            print("Run: python sft/train_sft.py")
            exit(1)
    
    if args.mode == "chat":
        interactive_chat(args.model_path)
    else:
        serve_api(args.model_path, args.host, args.port)

if __name__ == "__main__":
    main()