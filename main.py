import os
import sys
import logging

def print_banner():
    print("=" * 60)
    print("       SYNTHAGENT")
    print("=" * 60)

def run_onboarding():
    print("=" * 60)
    print("                AGENT ONBOARDING SETUP")
    print("=" * 60)
    print("It looks like some API keys are not configured yet.")
    
    if os.path.exists(".env"):
        print("[Warning] .env already exists and will be overwritten.")
        confirm = input("Continue? (y/N): ").strip().lower()
        if confirm != "y":
            print("Setup cancelled.")
            sys.exit(1)
    
    print("Please enter the values below. They will be saved to your local .env file.\n")
    
    nvidia_key = input("Enter your NVIDIA NIM API Key: ").strip()
    tavily_key = input("Enter your Tavily Web Search API Key: ").strip()
    model = input("Enter NVIDIA Model [default: meta/llama-3.1-70b-instruct]: ").strip()
    if not model:
        model = "meta/llama-3.1-70b-instruct"
        
    with open(".env", "w", encoding="utf-8") as f:
        f.write(f"NVIDIA_API_KEY={nvidia_key}\n")
        f.write(f"TAVILY_API_KEY={tavily_key}\n")
        f.write(f"NVIDIA_MODEL={model}\n")
        f.write("MEMORY_DIR=agent_memory\n")
        
    print("\n[Success] Configuration saved to .env!")
    print("=" * 60 + "\n")

def check_keys_configured() -> bool:
    if not os.path.exists(".env"):
        return False
    # Read keys from .env directly to avoid import issues before write
    keys = {}
    try:
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    keys[k] = v
    except Exception:
        return False
        
    nvidia = keys.get("NVIDIA_API_KEY", "")
    tavily = keys.get("TAVILY_API_KEY", "")
    
    if not nvidia or not tavily or "your_" in nvidia or "your_" in tavily:
        return False
    return True

def main():
    print_banner()

    # Perform onboarding if keys aren't configured yet
    if not check_keys_configured():
        run_onboarding()

    # Now we can safely import config and harness since .env exists and is populated
    from harness import AgentHarness

    # Set up logging to file and console
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler("agent.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)

    # Interactive input
    try:
        task = input("Enter the task for the agent: ").strip()
        if not task:
            print("Task cannot be empty. Exiting.")
            return

        success_criteria = input("Enter the success criteria: ").strip()
        if not success_criteria:
            print("Success criteria cannot be empty. Exiting.")
            return

        print("\nStarting Agent Harness...")
        harness = AgentHarness()
        result = harness.execute_task(task, success_criteria)

        print("\n" + "=" * 60)
        print("                        FINAL RESULT")
        print("=" * 60)
        print(f"Status: {'PASSED' if result['passed'] else 'FAILED'}")
        print(f"Verifier Score: {result['score']}")
        print(f"Run ID: {result['run_id']}")
        print(f"Final output:\n{result['final_output']}")
        print("=" * 60)

    except KeyboardInterrupt:
        print("\nExecution interrupted by user.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()
