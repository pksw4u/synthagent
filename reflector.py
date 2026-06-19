import json
from llm import LLMClient

class Reflector:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def reflect_and_revise(
        self,
        task: str,
        success_criteria: str,
        current_p: str,
        current_t: dict,
        current_s: dict,
        trajectory: list,
        score: float,
        critique: str
    ) -> dict:
        """Diagnose failure and revise Prompt P, Tool Plan T, and Strategy S in-place."""
        system_prompt = (
            "You are the Reflector (R) in a Code-as-Harness agent loop.\n"
            "An agent run has failed to fully meet the success criteria (Score: {score}).\n"
            "Your job is to diagnose the failure: Was it a bad prompt (P)? Wrong tool plan (T)? Ineffective strategy (S)? Or poor execution?\n"
            "Then, you must revise P, T, and S in-place to correct the issues and improve the next iteration.\n\n"
            "Your response must be a JSON object containing:\n"
            "1. 'diagnosis': An explanation of why the agent failed.\n"
            "2. 'revised_prompt_p': The updated Task Prompt P with new rules/guidelines.\n"
            "3. 'revised_tool_plan_t': The updated Tool Plan T.\n"
            "4. 'revised_strategy_s': The updated Strategy S.\n"
            "5. 'lessons_learned': A short summary of lessons learned for persistent memory."
        ).format(score=score)

        user_prompt = (
            f"--- TASK ---\n{task}\n\n"
            f"--- SUCCESS CRITERIA ---\n{success_criteria}\n\n"
            f"--- CURRENT PROMPT P ---\n{current_p}\n\n"
            f"--- CURRENT TOOL PLAN T ---\n{json.dumps(current_t, indent=2)}\n\n"
            f"--- CURRENT STRATEGY S ---\n{json.dumps(current_s, indent=2)}\n\n"
            f"--- VERIFIER SCORE ---\n{score}\n\n"
            f"--- VERIFIER CRITIQUE ---\n{critique}\n\n"
            f"--- TRAJECTORY ---\n{json.dumps(trajectory, indent=2)}\n\n"
            "Diagnose the issues and produce the revised P, T, and S components."
        )

        schema_instruction = (
            "Response MUST follow this JSON schema:\n"
            "{\n"
            "  \"diagnosis\": \"Diagnosis explanation...\",\n"
            "  \"revised_prompt_p\": \"Revised Task Prompt P content...\",\n"
            "  \"revised_tool_plan_t\": {\n"
            "     \"selected_tools\": [\"tool_name1\"],\n"
            "     \"sequence_rules\": \"Updated rules...\"\n"
            "  },\n"
            "  \"revised_strategy_s\": {\n"
            "     \"style\": \"Strategy style\",\n"
            "     \"execution_steps\": \"Updated steps...\"\n"
            "  },\n"
            "  \"lessons_learned\": \"Short summary of lessons learned...\"\n"
            "}"
        )

        try:
            result = self.llm.generate_json(system_prompt, user_prompt, schema_instruction)
            return result
        except Exception as e:
            # Fallback in case of LLM error
            return {
                "diagnosis": f"Reflector failed to execute: {str(e)}",
                "revised_prompt_p": current_p,
                "revised_tool_plan_t": current_t,
                "revised_strategy_s": current_s,
                "lessons_learned": "Avoid LLM decoding errors in the next run."
            }
