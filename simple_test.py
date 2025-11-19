#!/usr/bin/env python3
"""
Super simple test
"""
print("Starting test...")

try:
    from chat_with_transformers import SimpleChat
    print("Imported SimpleChat successfully")
    
    chatbot = SimpleChat(model_path="../models/rlhf-model")
    print("Created SimpleChat instance")
    
    response = chatbot.generate_response("Hello", max_new_tokens=20)
    print(f"Response: '{response}'")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

print("Test completed")