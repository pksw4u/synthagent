import json
import logging
from llm import LLMClient
from tools import AVAILABLE_TOOLS_SCHEMA, call_tool
from memory import LocalMemoryStore
from mpg import MetaPromptGenerator
from verifier import Verifier
from reflector import Reflector

logger = logging.getLogger("agent.harness")

class AgentHarness:
    def __init__(self, llm_client: LLMClient = None):
        self.llm = llm_client or LLMClient()
        self.memory = LocalMemoryStore(llm_client=self.llm)
        self.mpg = MetaPromptGenerator(self.llm)
        self.verifier = Verifier(self.llm)
        self.reflector = Reflector(self.llm)

    def run_planner_step(self, prompt_p: str, tool_plan: dict, strategy: dict, trajectory: list) -> dict:
        """Query LLM to decide the next step."""
        system_prompt = (
            f"You are the Planner in a Code-as-Harness agent loop.\n"
            f"Your current task prompt/constraints (P):\n{prompt_p}\n\n"
            f"Your tool plan (T):\n{json.dumps(tool_plan, indent=2)}\n\n"
            f"Your strategy (S):\n{json.dumps(strategy, indent=2)}\n\n"
            "Analyze the trajectory of previous steps and decide what step to take next.\n"
            "You can choose to call a tool or conclude that you are finished.\n\n"
            "You MUST respond with a JSON object containing:\n"
            "1. 'thought': Explain your reasoning for the next action.\n"
            "2. 'action': The name of the tool to call, or 'finish'.\n"
            "3. 'args': A dictionary of arguments for the tool (leave empty if finishing).\n"
            "4. 'final_answer': (Only if action is 'finish') Your final answer or explanation of the task result."
        )

        user_prompt = (
            f"--- TRAJECTORY ---\n{json.dumps(trajectory, indent=2) if trajectory else 'No steps taken yet.'}\n\n"
            "Select your next action."
        )

        schema_instruction = (
            "Response MUST follow this JSON schema:\n"
            "{\n"
            "  \"thought\": \"Detailed reasoning about the current state and what to do...\",\n"
            "  \"action\": \"tavily_search | read_file | write_file | list_directory | execute_python | finish\",\n"
            "  \"args\": {},\n"
            "  \"final_answer\": \"(If finishing) Final result / output summary\"\n"
            "}"
        )

        try:
            return self.llm.generate_json(system_prompt, user_prompt, schema_instruction)
        except Exception as e:
            logger.exception("Planner step generation failed")
            return {
                "thought": f"Failed to generate planner step: {str(e)}",
                "action": "finish",
                "args": {},
                "final_answer": f"Error during execution: {str(e)}"
            }

    def run_pev_loop(
        self,
        task: str,
        success_criteria: str,
        prompt_p: str,
        tool_plan: dict,
        strategy: dict,
        run_id: str,
        max_steps: int = 10
    ) -> tuple[str, list]:
        """Runs the Planner-Executor-Verifier loop for a single attempt."""
        trajectory = []
        final_answer = ""

        print(f"\n[PEV Loop] Starting execution using strategy: {strategy.get('style', 'Default')}")
        
        for step_num in range(1, max_steps + 1):
            print(f"\n--- Step {step_num} of {max_steps} ---")
            
            # 1. Planner decides next step
            step_decision = self.run_planner_step(prompt_p, tool_plan, strategy, trajectory)
            thought = step_decision.get("thought", "")
            action = step_decision.get("action", "finish")
            args = step_decision.get("args", {})
            
            print(f"Thought: {thought}")
            print(f"Action: {action} (args: {args})")

            if action == "finish":
                final_answer = step_decision.get("final_answer", "No final answer provided.")
                print(f"\nPlanner completed execution. Final Answer:\n{final_answer}")
                break

            # 2. Executor executes tool
            observation = call_tool(action, args)
            print(f"Observation (len: {len(observation)}): {observation[:200]}...")

            # 3. Store step in trajectory
            step_record = {
                "step": step_num,
                "thought": thought,
                "action": action,
                "args": args,
                "observation": observation
            }
            trajectory.append(step_record)
            self.memory.append_trajectory_step(run_id, step_record)

        else:
            final_answer = "Execution halted: Step limit reached without planner finishing."
            print(f"\n{final_answer}")

        return final_answer, trajectory

    def execute_task(self, task: str, success_criteria: str, max_attempts: int = 3, max_steps_per_attempt: int = 25) -> dict:
        """Coordinates the entire life-cycle of MPG -> PEV -> Verifier -> Reflector -> Loop."""
        print(f"Initializing task: {task}")
        print(f"Success Criteria: {success_criteria}")

        # Start a new run in the memory store
        run_id = self.memory.start_new_run(task, success_criteria)
        history = self.memory.get_relevant_history(task)

        # 1. Meta-Prompt Generator (MPG) synthesizes initial P, T, S
        print("\n[MPG] Synthesizing initial Task Prompt (P), Tool Plan (T), and Strategy (S)...")
        mpg_data = self.mpg.generate(task, success_criteria, AVAILABLE_TOOLS_SCHEMA, history)
        prompt_p = mpg_data.get("prompt_p", "")
        tool_plan = mpg_data.get("tool_plan_t", {})
        strategy = mpg_data.get("strategy_s", {})
        
        self.memory.update_run_components(run_id, prompt_p, tool_plan, strategy)

        attempt = 1
        while attempt <= max_attempts:
            print(f"\n================ ATTEMPT {attempt} OF {max_attempts} ================")
            
            # 2. Run PEV Loop
            final_output, trajectory = self.run_pev_loop(
                task, success_criteria, prompt_p, tool_plan, strategy, run_id, max_steps=max_steps_per_attempt
            )

            # 3. Verifier (V) evaluates the outcome
            print("\n[Verifier] Running verification...")
            verification = self.verifier.verify(task, success_criteria, trajectory, final_output)
            score = verification.get("score", 0.0)
            passed = verification.get("passed", False)
            critique = verification.get("critique", "")
            suggested_fixes = verification.get("suggested_fixes", "")

            print(f"Verifier Score: {score}")
            print(f"Passed: {passed}")
            print(f"Critique: {critique}")
            if suggested_fixes:
                print(f"Suggested fixes: {suggested_fixes[:200]}...")

            # Update run record
            run_data = self.memory.load_run(run_id)
            run_data["verifier_score"] = score
            run_data["verifier_critique"] = critique
            run_data["verifier_suggested_fixes"] = suggested_fixes
            run_data["status"] = "success" if passed else "failed"
            self.memory.save_run(run_id, run_data)

            if passed:
                print("\n[Success] Task passed verification!")
                self.memory.add_lesson(task, success_criteria, score, critique, "Successful implementation on attempt " + str(attempt))
                return {
                    "run_id": run_id,
                    "passed": True,
                    "score": score,
                    "critique": critique,
                    "suggested_fixes": suggested_fixes,
                    "final_output": final_output
                }

            # 4. Reflector (R) diagnoses failure and updates components
            if attempt < max_attempts:
                print("\n[Reflector] Diagnosing failure and revising P, T, S for the next attempt...")
                reflection = self.reflector.reflect_and_revise(
                    task, success_criteria, prompt_p, tool_plan, strategy, trajectory, score, critique
                )
                
                # Update P, T, S from reflection
                prompt_p = reflection.get("revised_prompt_p", prompt_p)
                tool_plan = reflection.get("revised_tool_plan_t", tool_plan)
                strategy = reflection.get("revised_strategy_s", strategy)
                lessons_learned = reflection.get("lessons_learned", "")
                
                self.memory.update_run_components(run_id, prompt_p, tool_plan, strategy)
                self.memory.add_lesson(task, success_criteria, score, critique, lessons_learned)
                print(f"Diagnosis: {reflection.get('diagnosis')}")
                print(f"Lessons Learned: {lessons_learned}")
            
            attempt += 1

        print("\n[Failed] Completed all attempts without passing verification.")
        return {
            "run_id": run_id,
            "passed": False,
            "score": score,
            "critique": critique,
            "suggested_fixes": suggested_fixes,
            "final_output": final_output
        }
