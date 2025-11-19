# deploy/chat_with_transformers.py
# Windows-compatible alternative to vLLM using transformers
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextGenerationPipeline
import warnings
warnings.filterwarnings("ignore")

class SimpleChat:
    def __init__(self, model_path="../models", model_name=None):
        """
        Initialize the chat interface with a local model.
        
        Args:
            model_path: Path to the models directory
            model_name: Name of the specific model (e.g., 'rlhf-model', 'sft-model')
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Determine which model to load
        if model_name:
            full_model_path = os.path.join(model_path, model_name)
        else:
            # Try to find the best available model
            possible_models = ['rlhf-model', 'sft-model']
            full_model_path = None
            for model in possible_models:
                test_path = os.path.join(model_path, model)
                if os.path.exists(test_path) and os.path.exists(os.path.join(test_path, "config.json")):
                    full_model_path = test_path
                    print(f"Found model: {model}")
                    break
            
            if full_model_path is None:
                # Fallback to distilgpt2 if no trained model is found
                print("No trained model found, using distilgpt2 as fallback")
                full_model_path = "distilgpt2"
        
        print(f"Loading model from: {full_model_path}")
        
        try:
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(full_model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                full_model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            
            # Set pad_token if not exists
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Create pipeline
            self.pipeline = TextGenerationPipeline(
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1
            )
            
            print("Model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Falling back to distilgpt2...")
            self.tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
            self.model = AutoModelForCausalLM.from_pretrained("distilgpt2")
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            self.pipeline = TextGenerationPipeline(
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1
            )

    def generate_response(self, prompt, max_new_tokens=100, temperature=0.7, do_sample=True):
        """Generate a response to the given prompt."""
        try:
            # Format prompt for chat
            formatted_prompt = f"User: {prompt}\nAssistant:"
            
            # Tokenize with attention mask
            encoding = self.tokenizer(
                formatted_prompt, 
                return_tensors="pt", 
                padding=True, 
                truncation=True,
                max_length=1024
            )
            inputs = encoding['input_ids']
            attention_mask = encoding['attention_mask']
            
            # Generate response using the model directly with better control
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    no_repeat_ngram_size=3,  # Prevent repetition
                    num_return_sequences=1
                )
            
            # Decode only the new tokens (response part)
            response = self.tokenizer.decode(
                outputs[0][inputs.shape[-1]:], 
                skip_special_tokens=True
            )
            
            # Clean up response
            response = response.strip()
            if response.startswith("Assistant:"):
                response = response[10:].strip()
            
            # Stop at next "User:" if present
            if "User:" in response:
                response = response.split("User:")[0].strip()
                
            return response if response else "I'm sorry, I couldn't generate a response."
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return "Sorry, I encountered an error generating a response."

    def chat_interactive(self):
        """Start an interactive chat session."""
        print("\n=== Interactive Chat ===")
        print("Type 'quit', 'exit', or 'q' to end the conversation")
        print("=" * 40)
        
        while True:
            try:
                user_input = input("\nUser: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                print("Assistant:", end=" ")
                response = self.generate_response(user_input)
                print(response)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")

def main():
    """Main function to run the chat interface."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Chat with your trained model")
    parser.add_argument("--model-path", default="../models", help="Path to models directory")
    parser.add_argument("--model-name", default=None, help="Specific model name to use")
    parser.add_argument("--max-tokens", type=int, default=100, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Generation temperature")
    
    args = parser.parse_args()
    
    # Initialize chat
    chat = SimpleChat(args.model_path, args.model_name)
    
    # Start interactive chat
    chat.chat_interactive()

if __name__ == "__main__":
    main()