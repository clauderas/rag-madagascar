from groq import Groq
from apps.api.repositories.interfaces import LLMGateway


class GroqLLMGateway(LLMGateway):

    def __init__(self, api_key: str, model: str = "openai/gpt-oss-20b"):
        if not api_key:
            raise ValueError("GROQ_API_KEY requis")
        self.client = Groq(api_key=api_key)
        self.model  = model

    def generate(self, system_prompt: str, user_prompt: str,
                 temperature: float = 0.1, max_tokens: int = 600) -> str:
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return r.choices[0].message.content
