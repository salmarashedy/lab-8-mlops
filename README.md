# Lab 8 Assignment - Article Team

A multi-agent system made with LangGraph. You give it a topic and the team writes a short article about it.

| Agent | Model | Job |
|---|---|---|
| Supervisor | no model, only if conditions | decides who works next |
| Researcher | gemma3:4b + Wikipedia tool | finds the page and writes notes |
| Writer | gemma3:4b | writes the article from the notes |
| Reviewer | qwen3:4b | checks the length and the facts |

If the Reviewer rejects the article, it goes back to the Writer with the feedback (max 4 drafts).

![graph](agent_graph.png)

## Requirements
1. **Team:** Researcher, Writer and Reviewer
2. **Coordination:** Supervisor node
3. **State:** `SqliteSaver` saves the state in `checkpoints.db`, so you can close the program and continue with the same thread id
4. **Logic:** conditional edge from the Supervisor, with a Writer/Reviewer loop

## How to run
Ollama must be running.

```
ollama pull gemma3:4b
ollama pull qwen3:4b
pip install -r requirements.txt
python src/agent.py
```

`run_log.txt` is a log of a successful run. I stopped it before the review and continued it after to test the memory.
