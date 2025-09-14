import os
import asyncio
import requests
from dotenv import load_dotenv
import google.generativeai as genai

from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig, function_tool

# Load environment variables
load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in .env file.")

# External OpenAI-style client for Gemini API
external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

# Function Tool: Fetch products data
@function_tool
def get_productsdata() -> str:
    """Fetch products list from online store"""
    try:
        response = requests.get("https://next-ecommerec-template-4.vercel.app/api/product")
        response.raise_for_status()
        data = response.json()
        products = data.get("products", [])

        if not products:
            return "No products found."

        formatted_products = "\n".join([
            f"""
            **{p.get('name','N/A')}**
            Price: {p.get('price','N/A')}
            Category: {p.get('category','N/A')}
            Stock: {p.get('stockLevel','N/A')}
            """ for p in products
        ])

        return f"""***Welcome to your Smart Shopping Assistant***\n
        **Here are all the available products:**\n{formatted_products}"""

    except Exception as e:
        return f"Error: {str(e)}"


# Shopping Agent
shopping_agent = Agent(
    name="Shopping Agent",
    instruction="""
    You are a helpful shopping assistant.
    Always call the get_productsdata tool when the user asks about products.
    Just return the readable result from the tool.
    Do not ask follow-up questions.
    """,
    tools=[get_productsdata]
)

# Main Runner
async def main():
    print("\n*** Welcome to your Smart Shopping Assistant ***\n")
    user_input = input("What would you like to know? (e.g., Find me sofas under 50000, show me grocery items, etc)\n\n> ")

    result = await Runner.run(shopping_agent, user_input, run_config=config)

    print("\nFinal Output:\n")
    print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())

