"""LLM integration using Hugging Face Inference Client"""

import os
import asyncio

from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain.prompts import PromptTemplate

# Load environment variables
load_dotenv()

HF_API_TOKEN = os.getenv("HF_API_TOKEN")

if not HF_API_TOKEN:
    raise ValueError("HF_API_TOKEN not found in .env file")

print("HF TOKEN LOADED: YES")

# Create Hugging Face client
client = InferenceClient(
    token=HF_API_TOKEN,
)
def hf_generate(prompt: str) -> str:
    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    response = client.chat_completion(
        messages=messages,
        model="Qwen/Qwen2.5-7B-Instruct",
        max_tokens=150,
        temperature=0.1,
    )

    return response.choices[0].message.content.strip()




class LLMManager:
    """Manager for LLM operations"""

    def __init__(self):
        self.query_prompt = PromptTemplate(
            input_variables=[
                "schema",
                "natural_language",
                "db_type",
            ],
            template="""
You are an expert SQL generator.

Database Type:
{db_type}

Schema:
{schema}

Natural Language:
{natural_language}

Rules:
1. Return ONLY SQL.
2. No markdown.
3. No explanation.
4. Use only tables from the schema.
5. Generate valid {db_type} syntax.

SQL:
"""
        )

    async def generate_query(
        self,
        schema: str,
        natural_language: str,
        db_type: str,
    ) -> str:

        prompt = self.query_prompt.format(
            schema=schema,
            natural_language=natural_language,
            db_type=db_type,
        )

        loop = asyncio.get_running_loop()

        sql = await loop.run_in_executor(
            None,
            hf_generate,
            prompt,
        )

        return sql.strip()

    def validate_query(
        self,
        query: str,
        db_type: str,
    ) -> bool:
        return True


llm_manager = LLMManager()