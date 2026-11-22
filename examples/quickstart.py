"""30-second plug-and-play quickstart for saas-gym."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from saas_gym import SaaSGymEnv, ToolCallAction


def main() -> None:
    env = SaaSGymEnv(split="eval_gold", reward_mode="shaped")
    tasks = env.list_tasks()
    print(f"Loaded {len(tasks)} bespoke Gold tasks with {len(env.get_openai_tools())} tools.")

    # Reset the first Gold task into an isolated 18-table in-memory SQLite episode
    step = env.reset(task_id=tasks[0]["task_id"])
    obs = step.observation
    st = env.state()
    print(f"\nTask    : {obs.task_id} ({st.difficulty}, max_steps={obs.max_steps})")
    print(f"Ticket  : {obs.ticket_id} | Date: {obs.metadata['current_date']}")
    print(f"Prompt  : {obs.prompt}\n")

    # Example read tool call: inspect the incoming support ticket
    step = env.step(ToolCallAction(tool="helpdesk_get_ticket", arguments={"ticket_id": obs.ticket_id}))
    ticket = (step.observation.last_tool_result or {})["ticket"]
    print(f"Subject : {ticket['subject']}")
    print(f"Account : {ticket['account_id']}")

    # Finish early to inspect deterministic verification output (0.0 for incomplete work)
    done_step = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "Quickstart demo run."}))
    ver = done_step.info["verification"]
    print(f"\nDone={done_step.done} | Reward={done_step.reward} | StrictPass={ver['strict_pass']}")
    print(f"Checks failed ({len(ver['checks_failed'])}): {ver['checks_failed'][:5]}")
    env.close()


if __name__ == "__main__":
    main()
