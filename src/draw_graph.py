from agent import graph

# Save the graph as an image (uses the mermaid.ink website so it needs internet)
with open("agent_graph.png", "wb") as f:
    f.write(graph.get_graph().draw_mermaid_png())
print("Saved agent_graph.png")
