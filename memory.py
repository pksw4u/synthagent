import os
import json
import uuid
import datetime
from config import MEMORY_DIR

class LocalMemoryStore:
    def __init__(self, base_dir: str = None, llm_client=None):
        self.base_dir = base_dir or MEMORY_DIR
        self.runs_dir = os.path.join(self.base_dir, "runs")
        self.lessons_file = os.path.join(self.base_dir, "lessons.json")
        self.llm = llm_client
        
        os.makedirs(self.runs_dir, exist_ok=True)
        if not os.path.exists(self.lessons_file):
            with open(self.lessons_file, "w") as f:
                json.dump([], f)

    def start_new_run(self, task: str, success_criteria: str) -> str:
        """Create a new run trace and return the run ID."""
        run_id = str(uuid.uuid4())
        run_data = {
            "run_id": run_id,
            "timestamp": datetime.datetime.now().isoformat(),
            "task": task,
            "success_criteria": success_criteria,
            "mpg_synthesized": None, # (P, T, S)
            "trajectory": [], # List of steps (Plan, Action, Observation, Reflection)
            "verifier_score": 0.0,
            "verifier_critique": "",
            "reflections": [],
            "status": "running"
        }
        self.save_run(run_id, run_data)
        return run_id

    def save_run(self, run_id: str, data: dict):
        """Save a run's state to disk."""
        filepath = os.path.join(self.runs_dir, f"{run_id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_run(self, run_id: str) -> dict:
        """Load a run's state from disk."""
        filepath = os.path.join(self.runs_dir, f"{run_id}.json")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Run {run_id} not found.")
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    def append_trajectory_step(self, run_id: str, step: dict):
        """Append a step to a run's trajectory."""
        run_data = self.load_run(run_id)
        run_data["trajectory"].append(step)
        self.save_run(run_id, run_data)

    def update_run_components(self, run_id: str, prompt_p: str, tool_plan_t: dict, strategy_s: dict):
        """Update P, T, S components of a run."""
        run_data = self.load_run(run_id)
        run_data["mpg_synthesized"] = {
            "prompt_p": prompt_p,
            "tool_plan_t": tool_plan_t,
            "strategy_s": strategy_s
        }
        self.save_run(run_id, run_data)

    def add_lesson(self, task: str, success_criteria: str, score: float, critique: str, lessons_learned: str):
        """Persist a lesson learned from a completed/failed run."""
        lessons = []
        try:
            with open(self.lessons_file, "r", encoding="utf-8") as f:
                lessons = json.load(f)
        except Exception:
            pass

        embedding = None
        if self.llm:
            embedding = self.llm.embed([task], input_type="passage")
            embedding = embedding[0] if embedding else None

        lessons.append({
            "timestamp": datetime.datetime.now().isoformat(),
            "task": task,
            "success_criteria": success_criteria,
            "score": score,
            "critique": critique,
            "lessons_learned": lessons_learned,
            "embedding": embedding
        })

        with open(self.lessons_file, "w", encoding="utf-8") as f:
            json.dump(lessons, f, indent=2)

    def get_relevant_history(self, task: str, top_k: int = 5) -> list:
        try:
            with open(self.lessons_file, "r", encoding="utf-8") as f:
                lessons = json.load(f)
        except Exception:
            return []

        if not lessons:
            return []

        if not self.llm:
            return lessons[-top_k:]

        query_embedding = self.llm.embed([task], input_type="query")
        if not query_embedding:
            return lessons[-top_k:]

        query_vec = query_embedding[0]
        scored = []
        for lesson in lessons:
            emb = lesson.get("embedding")
            if emb:
                sim = self.llm.cosine_similarity(query_vec, emb)
                scored.append((sim, lesson))
            else:
                scored.append((0.0, lesson))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [lesson for _, lesson in scored[:top_k]]
        for r in results:
            r.pop("embedding", None)
        return results
