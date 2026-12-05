
import ollama
import random

def query_ollama_once(prompt: str, model: str, max_tokens: int, temp: float = 0.8) -> list:
    # initialize the client
    client = ollama.Client()

    available_models = [m.model for m in client.list().models]
    if model not in available_models:
        raise ValueError(f"Model {model} not found, available: {available_models}")

    # get response
    response = client.generate(model=model,
                               prompt=prompt,
                               options={
                                   'temperature': temp,
                                   'num_predict': max_tokens,
                                   'num_ctx': 18000,
                                   'seed': random.randint(0, 2**31 - 1)
                               })

    return response.response