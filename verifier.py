import json
from llm import LLMClient

class Verifier:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def verify(self, task: str, success_criteria: str, trajectory: list, final_output: str) -> dict:
        """Run verification on the current task and trajectory."""
        # We can implement simple hard-verification checks if requested,
        # but the primary fallback/powerful verifier is the Soft Verifier (LLM-as-judge).
        
        system_prompt = (
            "You are the Verifier (V) in a Code-as-Harness agent loop.\n"
            "Your job is to objectively evaluate whether the agent has completed the task and met the success criteria.\n"
            "You must review the task, the success criteria, the trajectory (steps taken), and the final output.\n\n"
            "Your response must be a JSON object containing:\n"
            "1. 'score': A float between 0.0 (complete failure) and 1.0 (perfect success).\n"
            "2. 'passed': A boolean indicating if the run meets the requirements (typically score >= 0.85).\n"
            "3. 'critique': A detailed, objective critique explaining what was done well and what was missing or incorrect.\n"
            "4. 'suggested_fixes': Specific recommendations on how to fix remaining errors."
        )

        trajectory_str = json.dumps(trajectory, indent=2)

        user_prompt = (
            f"--- TASK ---\n{task}\n\n"
            f"--- SUCCESS CRITERIA ---\n{success_criteria}\n\n"
            f"--- FINAL OUTPUT ---\n{final_output}\n\n"
            f"--- TRAJECTORY ---\n{trajectory_str}\n\n"
            "Evaluate the results. Your output MUST be a JSON object with keys: 'score', 'passed', 'critique', and 'suggested_fixes'."
        )

        schema_instruction = (
            "Response MUST follow this JSON schema:\n"
            "{\n"
            "  \"score\": 0.95,\n"
            "  \"passed\": true,\n"
            "  \"critique\": \"Detailed critique...\",\n"
            "  \"suggested_fixes\": \"Steps to improve...\"\n"
            "}"
        )

        try:
            result = self.llm.generate_json(system_prompt, user_prompt, schema_instruction)
            return result
        except Exception as e:
            return {
                "score": 0.0,
                "passed": False,
                "critique": f"Verifier failed to run: {str(e)}",
                "suggested_fixes": "Retry verification or check agent log output."
            }
