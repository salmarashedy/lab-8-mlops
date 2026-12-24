import sqlite3
import sys
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from state import AgentState
from nodes import supervisor_node, researcher_node, writer_node, reviewer_node

# 1. Initialize Graph
workflow = StateGraph(AgentState)

# 2. Add Nodes
workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Researcher", researcher_node)
workflow.add_node("Writer", writer_node)
workflow.add_node("Reviewer", reviewer_node)

# 3. Add Edges (everyone goes back to the supervisor)
workflow.add_edge(START, "Supervisor")
workflow.add_edge("Researcher", "Supervisor")
workflow.add_edge("Writer", "Supervisor")
workflow.add_edge("Reviewer", "Supervisor")

# 4. Conditional Edge
workflow.add_conditional_edges(
    "Supervisor",
    lambda state: state["next_step"],
    {"Researcher": "Researcher", "Writer": "Writer", "Reviewer": "Reviewer", "FINISH": END},
)

# 5. Compile with memory
# In the lab we used MemorySaver, but it is lost when the program closes.
# SqliteSaver saves the state in a file so we can continue later.
conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
graph = workflow.compile(
    checkpointer=SqliteSaver(conn),
    interrupt_before=["Reviewer"], # human check before the review
)

COLORS = {"Researcher": "\033[96m", "Writer": "\033[94m", "Reviewer": "\033[93m"}


def log(text, color=""):
    """Print the text and also save it in run_log.txt"""
    print(f"{color}{text}\033[0m" if color else text)
    with open("run_log.txt", "a", encoding="utf-8") as f:
        f.write(text + "\n")


def ask(question):
    """input() but the answer is saved in the log too"""
    answer = input(question).strip()
    with open("run_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{question}{answer}\n")
    return answer


# 6. Run Loop
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore

    log("--- Article Team (Researcher -> Writer -> Reviewer) ---")
    thread_id = ask("Thread id: ")
    config = {"configurable": {"thread_id": thread_id}}

    # Check if this thread was saved before
    snapshot = graph.get_state(config)  # type: ignore
    if snapshot.next:
        log(f"[System]: Found saved work about '{snapshot.values['messages'][0].content}', continuing...")
        log(f"\n[Saved Draft]:\n{snapshot.values.get('draft')}")
        current_input = None
    elif snapshot.values:
        log("[System]: This thread is already finished, use another id.")
        sys.exit()
    else:
        topic = ask("Topic: ")
        current_input = {"messages": [HumanMessage(content=topic)]}

    paused = snapshot.next == ("Reviewer",)
    while True:
        if not paused:
            # "updates" returns only what each node changed
            for step in graph.stream(current_input, config=config, stream_mode="updates"):  # type: ignore
                for node, update in step.items():
                    if node == "Supervisor":
                        log(f"\n[Supervisor]: next -> {update['next_step']}")
                    elif node in COLORS:
                        log(f"\n[{node}]:\n{update['messages'][-1].content}", COLORS[node])
        paused = False

        # Handle Interrupt
        snapshot = graph.get_state(config)  # type: ignore
        if snapshot.next:
            log(f"\n--- Paused before {snapshot.next[0]} ---")
            if ask("Proceed with review? (yes/no): ").lower() == "yes":
                current_input = None # None means continue from the checkpoint
            else:
                log("[System]: Stopped. Use the same thread id to continue later.")
                break
        else:
            final_state = snapshot.values
            if final_state.get("review_status") == "approved":
                with open("article.md", "w", encoding="utf-8") as f:
                    f.write(f"{final_state['draft']}\n\nSource: {final_state['source']}\n")
                log(f"\n--- Task Complete (drafts: {final_state['revisions']}) ---")
                log("[System]: Approved article saved to 'article.md'", "\033[92m")
            else:
                log("\n--- Finished without an approved article ---", "\033[91m")
            break

    conn.close()
