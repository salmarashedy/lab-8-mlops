from typing import Annotated, List, TypedDict
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[List, add_messages] # add_messages appends the new messages to the old ones
    research_notes: str # written by the Researcher
    source: str # link of the wikipedia page
    draft: str # written by the Writer
    review_status: str # "approved" or "rejected"
    feedback: str
    revisions: int # how many drafts the Writer made so far
    next_step: str
