import asyncio
import os
from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load environment variables from a .env file if present
load_dotenv()


async def main() -> None:
    # Ensure the API key is loaded from the environment or .env file
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError(
            "OPENAI_API_KEY environment variable is not set. "
            "Add it to your .env file or set it in your terminal."
        )

    # Initialize the OpenAI model client (reads OPENAI_API_KEY automatically)
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")

    # Create the HR Assistant Agent
    agent = AssistantAgent(
        name="hr_assistant",
        model_client=model_client,
        system_message="You are an HR assistant.",
    )

    # Be explicit about what "5 lines" means so the LLM formats it cleanly
    task_prompt = (
        "Write a job description for a Junior Python Developer. "
        "Format the output strictly as a title line ('Junior Python Developer') "
        "followed by exactly 5 numbered bullet points (1 to 5), one sentence per line. "
        "Do not include any introductory or concluding text."
    )

    try:
        # Stream the agent's response directly to the console
        await Console(agent.run_stream(task=task_prompt))
    finally:
        # Always close the model client so the asyncio event loop exits cleanly
        await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())