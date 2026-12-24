from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage
from tools import search_wikipedia

# gemma is good at writing so it is used for the Researcher and the Writer
llm_writer = ChatOllama(model="gemma3:4b", temperature=0, num_ctx=4096)
# the rewrite needs some temperature, with 0 the Writer can repeat the same draft again and again
llm_rewriter = ChatOllama(model="gemma3:4b", temperature=0.5, num_ctx=4096)
# qwen3 is a thinking model so it is used for the review
# reasoning=True keeps the thinking part away from the final answer
llm_reviewer = ChatOllama(model="qwen3:4b", temperature=0, num_ctx=8192, reasoning=True)

MIN_WORDS = 50
MAX_WORDS = 80
MAX_REVISIONS = 4 # to not loop forever


def supervisor_node(state):
    """Decides who works next"""
    last_message = state["messages"][-1]

    # 1. Start -> Researcher
    if not last_message.name:
        return {"next_step": "Researcher"}

    # 2. Researcher finished -> Writer (if he found something)
    if last_message.name == "Researcher":
        if state.get("research_notes"):
            return {"next_step": "Writer"}
        return {"next_step": "FINISH"}

    # 3. Writer finished -> Reviewer
    if last_message.name == "Writer":
        return {"next_step": "Reviewer"}

    # 4. Reviewer finished -> check the status
    if last_message.name == "Reviewer":
        if state.get("review_status") == "approved":
            return {"next_step": "FINISH"}
        if state.get("revisions", 0) >= MAX_REVISIONS:
            return {"next_step": "FINISH"}
        return {"next_step": "Writer"} # loop back

    return {"next_step": "FINISH"}


def researcher_node(state):
    """Searches Wikipedia and writes notes"""
    topic = state["messages"][0].content

    # 1. Search using the tool
    result = search_wikipedia.invoke({"query": topic})
    if "error" in result:
        return {
            "messages": [AIMessage(content=f"Search failed: {result['error']}", name="Researcher")],
            "research_notes": "",
        }

    # 2. Turn the page into short notes
    prompt = f"""You are a Researcher.
    TASK: Write 6 short bullet points with the most important facts about "{topic}".
    RULE: Use ONLY the text below. Do NOT add facts from your own knowledge. Output only the bullet points.

    TEXT:
    {result['text']}"""
    response = llm_writer.invoke([HumanMessage(content=prompt)])

    return {
        "messages": [AIMessage(content=response.content, name="Researcher")],
        "research_notes": response.content,
        "source": result["url"],
    }


def writer_node(state):
    """Writes the article or fixes it"""
    topic = state["messages"][0].content
    notes = state["research_notes"]
    feedback = state.get("feedback", "")

    if feedback:
        prompt = f"""You are a Writer. The Reviewer rejected your article about "{topic}".

        FEEDBACK: {feedback}

        YOUR OLD ARTICLE:
        {state['draft']}

        RESEARCH NOTES:
        {notes}

        TASK: Rewrite the article to fix the feedback. Use ONLY facts from the notes.
        Write exactly 4 short sentences, each one about 15 words. You don't have to use all the notes.
        Output ONLY the article."""
        llm = llm_rewriter
    else:
        prompt = f"""You are a Writer.
        TASK: Write a short article about "{topic}" for beginners.
        Use ONLY facts from the notes. The article must be between {MIN_WORDS} and {MAX_WORDS} words.
        Output ONLY the article.

        RESEARCH NOTES:
        {notes}"""
        llm = llm_writer

    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        "messages": [AIMessage(content=response.content, name="Writer")],
        "draft": response.content,
        "revisions": state.get("revisions", 0) + 1,
    }


def reviewer_node(state):
    """Checks the length then checks the facts"""
    draft = state["draft"]
    words = len(draft.split())

    # 1. Check the length with python because LLMs are bad at counting
    if words < MIN_WORDS or words > MAX_WORDS:
        status = "rejected"
        review = f"The article is {words} words but it must be between {MIN_WORDS} and {MAX_WORDS} words."
        # tell the Writer exactly what to do, because it can't count the words itself
        target = (MIN_WORDS + MAX_WORDS) // 2
        if words > MAX_WORDS:
            review += f" Remove about {words - target} words by deleting the least important sentence."
        else:
            review += f" Add about {target - words} words using another fact from the notes."
    else:
        # 2. Length is ok, ask the LLM to check the facts
        prompt = f"""You are a Reviewer. Compare the article with the research notes.

        RESEARCH NOTES:
        {state['research_notes']}

        ARTICLE:
        {draft}

        Is there any claim in the article that is wrong or not supported by the notes?
        Simple rewording is fine. The article is short, so leaving out facts from the notes is also fine, do NOT reject for that.
        If the article is fine reply with only the word APPROVED.
        If not, reply with REJECTED and then list what to fix in 1 or 2 sentences."""
        response = llm_reviewer.invoke([HumanMessage(content=prompt)])
        answer = response.content.strip()

        # startswith is used because "NOT APPROVED" also contains APPROVED
        if answer.upper().startswith("APPROVED"):
            status = "approved"
            review = f"The facts match the notes and the length is ok ({words} words)."
        else:
            status = "rejected"
            review = answer.removeprefix("REJECTED").strip(" .:\n") or "The reviewer gave no answer, check the facts again."

    return {
        "messages": [AIMessage(content=f"Status: {status.upper()}. {review}", name="Reviewer")],
        "review_status": status,
        "feedback": review,
    }
