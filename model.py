
import ollama

def query_ollama_once(prompt: str, model: str, max_tokens: int, temp: float = 0.0) -> list:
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
                                   'num_predict': max_tokens
                               })

    return response.response