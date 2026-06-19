import json
from llm import LLMClient

class MetaPromptGenerator:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def generate(self, task: str, success_criteria: str, available_tools_schema: list, history: list) -> dict:
        system_prompt = (
            "You are the Meta-Prompt Generator (MPG), the core orchestrator of a meta-agent system.\n"
            "Your role is to analyze a given task, success criteria, available tools, and history of past attempts,\n"
            "and synthesize the components needed to run a Code-as-Harness agent loop.\n\n"
            "You must generate three outputs in JSON format:\n"
            "1. 'prompt_p': The Task Prompt P. This is a highly detailed instruction set customized for this specific task.\n"
            "   It must define the agent's role, format, constraints, and provide instructions on how to solve the task.\n"
            "2. 'tool_plan_t': The Tool Plan T. This lists which of the available tools are appropriate for this task,\n"
            "   how they should be orchestrated, schema restrictions, or sequencing rules.\n"
            "3. 'strategy_s': The Strategy S. Choose and define a specific runtime loop strategy (e.g. ReAct, Plan-and-Execute, Decompose-and-Solve)\n"
            "   and explain the step-by-step logic the agent should follow."
        )

        history_str = json.dumps(history, indent=2) if history else "No historical records or lessons available."
        tools_str = json.dumps(available_tools_schema, indent=2)

        user_prompt = (
            f"--- TASK ---\n{task}\n\n"
            f"--- SUCCESS CRITERIA ---\n{success_criteria}\n\n"
            f"--- AVAILABLE TOOLS ---\n{tools_str}\n\n"
            f"--- HISTORICAL ATTEMPTS & LESSONS ---\n{history_str}\n\n"
            "Generate the P, T, and S components. Your output MUST be a valid JSON object with keys: 'prompt_p', 'tool_plan_t', and 'strategy_s'."
        )

        schema_instruction = (
            "Response MUST follow this JSON schema:\n"
            "{\n"
            "  \"prompt_p\": \"Detailed task prompt instructions...\",\n"
            "  \"tool_plan_t\": {\n"
            "     \"selected_tools\": [\"tool_name1\", \"tool_name2\"],\n"
            "     \"sequence_rules\": \"Explanation of when to use which tool...\"\n"
            "  },\n"
            "  \"strategy_s\": {\n"
            "     \"style\": \"ReAct | Plan-and-Execute | Decompose-and-Solve\",\n"
            "     \"execution_steps\": \"Step-by-step reasoning strategy\"\n"
            "  }\n"
            "}"
        )

        result = self.llm.generate_json(system_prompt, user_prompt, schema_instruction)
        return result
